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

theorem publicBatchWrapper86_f1711 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 59) = a (.wire 46 19) * a (.wire 118 27) := by
  have c8121 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8122 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8123 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_14
  simp only [← c8121, ← c8122, ← c8123] at e_117_14
  have hr := e_117_14
  linear_combination hr

theorem publicBatchWrapper86_f1712 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 59) = a (.virt 200) := by
  have c8124 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8124

theorem publicBatchWrapper86_f1713 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 31) = a (.virt 8808) - a (.virt 17211) := by
  have c8125 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8126 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8127 := (publicBatchWrapper86_copies253 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_7
  simp only [← c8125, ← c8126, k3, ← c8127] at e_118_7
  have hr := e_118_7
  linear_combination hr

theorem publicBatchWrapper86_f1714 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 63) = a (.wire 46 19) * a (.wire 118 31) := by
  have c8128 := (publicBatchWrapper86_copies254 a h).1
  have c8129 := (publicBatchWrapper86_copies254 a h).2.1
  have c8130 := (publicBatchWrapper86_copies254 a h).2.2.1
  have e_117_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_15
  simp only [← c8128, ← c8129, ← c8130] at e_117_15
  have hr := e_117_15
  linear_combination hr

theorem publicBatchWrapper86_f1715 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 63) = a (.virt 200) := by
  have c8131 := (publicBatchWrapper86_copies254 a h).2.2.2.1
  exact c8131

theorem publicBatchWrapper86_f1716 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 35) = a (.virt 8809) - a (.virt 17212) := by
  have c8132 := (publicBatchWrapper86_copies254 a h).2.2.2.2.1
  have c8133 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.1
  have c8134 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_8
  simp only [← c8132, ← c8133, k3, ← c8134] at e_118_8
  have hr := e_118_8
  linear_combination hr

theorem publicBatchWrapper86_f1717 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 67) = a (.wire 46 19) * a (.wire 118 35) := by
  have c8135 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.1
  have c8136 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.1
  have c8137 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.1
  have e_117_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_16
  simp only [← c8135, ← c8136, ← c8137] at e_117_16
  have hr := e_117_16
  linear_combination hr

theorem publicBatchWrapper86_f1718 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 67) = a (.virt 200) := by
  have c8138 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c8138

theorem publicBatchWrapper86_f1719 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 39) = a (.virt 9003) - a (.virt 17206) := by
  have c8139 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8140 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8141 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_9
  simp only [← c8139, ← c8140, k3, ← c8141] at e_118_9
  have hr := e_118_9
  linear_combination hr

theorem publicBatchWrapper86_f1720 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 71) = a (.wire 46 55) * a (.wire 118 39) := by
  have c8142 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8143 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8144 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_17
  simp only [← c8142, ← c8143, ← c8144] at e_117_17
  have hr := e_117_17
  linear_combination hr

theorem publicBatchWrapper86_f1721 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 71) = a (.virt 200) := by
  have c8145 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8145

theorem publicBatchWrapper86_f1722 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 43) = a (.virt 9004) - a (.virt 17207) := by
  have c8146 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8147 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8148 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_10
  simp only [← c8146, ← c8147, k3, ← c8148] at e_118_10
  have hr := e_118_10
  linear_combination hr

theorem publicBatchWrapper86_f1723 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 75) = a (.wire 46 55) * a (.wire 118 43) := by
  have c8149 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8150 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8151 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_18
  simp only [← c8149, ← c8150, ← c8151] at e_117_18
  have hr := e_117_18
  linear_combination hr

theorem publicBatchWrapper86_f1724 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 75) = a (.virt 200) := by
  have c8152 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8152

theorem publicBatchWrapper86_f1725 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 47) = a (.virt 9005) - a (.virt 17208) := by
  have c8153 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8154 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8155 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_11
  simp only [← c8153, ← c8154, k3, ← c8155] at e_118_11
  have hr := e_118_11
  linear_combination hr

theorem publicBatchWrapper86_f1726 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 79) = a (.wire 46 55) * a (.wire 118 47) := by
  have c8156 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8157 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8158 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_117_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row117 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_117_19
  simp only [← c8156, ← c8157, ← c8158] at e_117_19
  have hr := e_117_19
  linear_combination hr

theorem publicBatchWrapper86_f1727 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 117 79) = a (.virt 200) := by
  have c8159 := (publicBatchWrapper86_copies254 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c8159

theorem publicBatchWrapper86_f1728 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 51) = a (.virt 9006) - a (.virt 17209) := by
  have c8160 := (publicBatchWrapper86_copies255 a h).1
  have c8161 := (publicBatchWrapper86_copies255 a h).2.1
  have c8162 := (publicBatchWrapper86_copies255 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_12
  simp only [← c8160, ← c8161, k3, ← c8162] at e_118_12
  have hr := e_118_12
  linear_combination hr

theorem publicBatchWrapper86_f1729 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 3) = a (.wire 46 55) * a (.wire 118 51) := by
  have c8163 := (publicBatchWrapper86_copies255 a h).2.2.2.1
  have c8164 := (publicBatchWrapper86_copies255 a h).2.2.2.2.1
  have c8165 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.1
  have e_119_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_0
  simp only [← c8163, ← c8164, ← c8165] at e_119_0
  have hr := e_119_0
  linear_combination hr

theorem publicBatchWrapper86_f1730 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 3) = a (.virt 200) := by
  have c8166 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.1
  exact c8166

theorem publicBatchWrapper86_f1731 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 55) = a (.virt 9007) - a (.virt 17210) := by
  have c8167 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.1
  have c8168 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.1
  have c8169 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_13
  simp only [← c8167, ← c8168, k3, ← c8169] at e_118_13
  have hr := e_118_13
  linear_combination hr

theorem publicBatchWrapper86_f1732 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 7) = a (.wire 46 55) * a (.wire 118 55) := by
  have c8170 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8171 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8172 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_1
  simp only [← c8170, ← c8171, ← c8172] at e_119_1
  have hr := e_119_1
  linear_combination hr

theorem publicBatchWrapper86_f1733 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 7) = a (.virt 200) := by
  have c8173 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8173

theorem publicBatchWrapper86_f1734 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 59) = a (.virt 9008) - a (.virt 17211) := by
  have c8174 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8175 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8176 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_14
  simp only [← c8174, ← c8175, k3, ← c8176] at e_118_14
  have hr := e_118_14
  linear_combination hr

theorem publicBatchWrapper86_f1735 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 11) = a (.wire 46 55) * a (.wire 118 59) := by
  have c8177 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8178 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8179 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_2
  simp only [← c8177, ← c8178, ← c8179] at e_119_2
  have hr := e_119_2
  linear_combination hr

theorem publicBatchWrapper86_f1736 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 11) = a (.virt 200) := by
  have c8180 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8180

theorem publicBatchWrapper86_f1737 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 63) = a (.virt 9009) - a (.virt 17212) := by
  have c8181 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8182 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8183 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_15
  simp only [← c8181, ← c8182, k3, ← c8183] at e_118_15
  have hr := e_118_15
  linear_combination hr

theorem publicBatchWrapper86_f1738 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 15) = a (.wire 46 55) * a (.wire 118 63) := by
  have c8184 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8185 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8186 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_3
  simp only [← c8184, ← c8185, ← c8186] at e_119_3
  have hr := e_119_3
  linear_combination hr

theorem publicBatchWrapper86_f1739 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 15) = a (.virt 200) := by
  have c8187 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8187

theorem publicBatchWrapper86_f1740 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 67) = a (.virt 9203) - a (.virt 17206) := by
  have c8188 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8189 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8190 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_16
  simp only [← c8188, ← c8189, k3, ← c8190] at e_118_16
  have hr := e_118_16
  linear_combination hr

theorem publicBatchWrapper86_f1741 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 19) = a (.wire 48 11) * a (.wire 118 67) := by
  have c8191 := (publicBatchWrapper86_copies255 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8192 := (publicBatchWrapper86_copies256 a h).1
  have c8193 := (publicBatchWrapper86_copies256 a h).2.1
  have e_119_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_4
  simp only [← c8191, ← c8192, ← c8193] at e_119_4
  have hr := e_119_4
  linear_combination hr

theorem publicBatchWrapper86_f1742 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 19) = a (.virt 200) := by
  have c8194 := (publicBatchWrapper86_copies256 a h).2.2.1
  exact c8194

theorem publicBatchWrapper86_f1743 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 71) = a (.virt 9204) - a (.virt 17207) := by
  have c8195 := (publicBatchWrapper86_copies256 a h).2.2.2.1
  have c8196 := (publicBatchWrapper86_copies256 a h).2.2.2.2.1
  have c8197 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_17
  simp only [← c8195, ← c8196, k3, ← c8197] at e_118_17
  have hr := e_118_17
  linear_combination hr

theorem publicBatchWrapper86_f1744 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 23) = a (.wire 48 11) * a (.wire 118 71) := by
  have c8198 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.1
  have c8199 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.1
  have c8200 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.1
  have e_119_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_5
  simp only [← c8198, ← c8199, ← c8200] at e_119_5
  have hr := e_119_5
  linear_combination hr

theorem publicBatchWrapper86_f1745 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 23) = a (.virt 200) := by
  have c8201 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.1
  exact c8201

theorem publicBatchWrapper86_f1746 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 75) = a (.virt 9205) - a (.virt 17208) := by
  have c8202 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8203 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8204 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_18
  simp only [← c8202, ← c8203, k3, ← c8204] at e_118_18
  have hr := e_118_18
  linear_combination hr

theorem publicBatchWrapper86_f1747 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 27) = a (.wire 48 11) * a (.wire 118 75) := by
  have c8205 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8206 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8207 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_6
  simp only [← c8205, ← c8206, ← c8207] at e_119_6
  have hr := e_119_6
  linear_combination hr

theorem publicBatchWrapper86_f1748 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 27) = a (.virt 200) := by
  have c8208 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8208

theorem publicBatchWrapper86_f1749 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 118 79) = a (.virt 9206) - a (.virt 17209) := by
  have c8209 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8210 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8211 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_118_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row118 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_118_19
  simp only [← c8209, ← c8210, k3, ← c8211] at e_118_19
  have hr := e_118_19
  linear_combination hr

theorem publicBatchWrapper86_f1750 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 31) = a (.wire 48 11) * a (.wire 118 79) := by
  have c8212 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8213 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8214 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_7
  simp only [← c8212, ← c8213, ← c8214] at e_119_7
  have hr := e_119_7
  linear_combination hr

theorem publicBatchWrapper86_f1751 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 31) = a (.virt 200) := by
  have c8215 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8215

theorem publicBatchWrapper86_f1752 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 3) = a (.virt 9207) - a (.virt 17210) := by
  have c8216 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8217 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8218 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_0
  simp only [← c8216, ← c8217, k3, ← c8218] at e_120_0
  have hr := e_120_0
  linear_combination hr

theorem publicBatchWrapper86_f1753 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 35) = a (.wire 48 11) * a (.wire 120 3) := by
  have c8219 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8220 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8221 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_8
  simp only [← c8219, ← c8220, ← c8221] at e_119_8
  have hr := e_119_8
  linear_combination hr

theorem publicBatchWrapper86_f1754 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 35) = a (.virt 200) := by
  have c8222 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8222

theorem publicBatchWrapper86_f1755 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 7) = a (.virt 9208) - a (.virt 17211) := by
  have c8223 := (publicBatchWrapper86_copies256 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8224 := (publicBatchWrapper86_copies257 a h).1
  have c8225 := (publicBatchWrapper86_copies257 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_1
  simp only [← c8223, ← c8224, k3, ← c8225] at e_120_1
  have hr := e_120_1
  linear_combination hr

theorem publicBatchWrapper86_f1756 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 39) = a (.wire 48 11) * a (.wire 120 7) := by
  have c8226 := (publicBatchWrapper86_copies257 a h).2.2.1
  have c8227 := (publicBatchWrapper86_copies257 a h).2.2.2.1
  have c8228 := (publicBatchWrapper86_copies257 a h).2.2.2.2.1
  have e_119_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_9
  simp only [← c8226, ← c8227, ← c8228] at e_119_9
  have hr := e_119_9
  linear_combination hr

theorem publicBatchWrapper86_f1757 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 39) = a (.virt 200) := by
  have c8229 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.1
  exact c8229

theorem publicBatchWrapper86_f1758 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 11) = a (.virt 9209) - a (.virt 17212) := by
  have c8230 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.1
  have c8231 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.1
  have c8232 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_2
  simp only [← c8230, ← c8231, k3, ← c8232] at e_120_2
  have hr := e_120_2
  linear_combination hr

theorem publicBatchWrapper86_f1759 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 43) = a (.wire 48 11) * a (.wire 120 11) := by
  have c8233 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.1
  have c8234 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8235 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_10
  simp only [← c8233, ← c8234, ← c8235] at e_119_10
  have hr := e_119_10
  linear_combination hr

theorem publicBatchWrapper86_f1760 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 43) = a (.virt 200) := by
  have c8236 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8236

theorem publicBatchWrapper86_f1761 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 15) = a (.virt 9403) - a (.virt 17206) := by
  have c8237 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8238 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8239 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_3
  simp only [← c8237, ← c8238, k3, ← c8239] at e_120_3
  have hr := e_120_3
  linear_combination hr

theorem publicBatchWrapper86_f1762 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 47) = a (.wire 48 47) * a (.wire 120 15) := by
  have c8240 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8241 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8242 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_11
  simp only [← c8240, ← c8241, ← c8242] at e_119_11
  have hr := e_119_11
  linear_combination hr

theorem publicBatchWrapper86_f1763 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 47) = a (.virt 200) := by
  have c8243 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8243

theorem publicBatchWrapper86_f1764 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 19) = a (.virt 9404) - a (.virt 17207) := by
  have c8244 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8245 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8246 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_4
  simp only [← c8244, ← c8245, k3, ← c8246] at e_120_4
  have hr := e_120_4
  linear_combination hr

theorem publicBatchWrapper86_f1765 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 51) = a (.wire 48 47) * a (.wire 120 19) := by
  have c8247 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8248 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8249 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_12
  simp only [← c8247, ← c8248, ← c8249] at e_119_12
  have hr := e_119_12
  linear_combination hr

theorem publicBatchWrapper86_f1766 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 51) = a (.virt 200) := by
  have c8250 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8250

theorem publicBatchWrapper86_f1767 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 23) = a (.virt 9405) - a (.virt 17208) := by
  have c8251 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8252 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8253 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_5
  simp only [← c8251, ← c8252, k3, ← c8253] at e_120_5
  have hr := e_120_5
  linear_combination hr

theorem publicBatchWrapper86_f1768 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 55) = a (.wire 48 47) * a (.wire 120 23) := by
  have c8254 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8255 := (publicBatchWrapper86_copies257 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8256 := (publicBatchWrapper86_copies258 a h).1
  have e_119_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_13
  simp only [← c8254, ← c8255, ← c8256] at e_119_13
  have hr := e_119_13
  linear_combination hr

theorem publicBatchWrapper86_f1769 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 55) = a (.virt 200) := by
  have c8257 := (publicBatchWrapper86_copies258 a h).2.1
  exact c8257

theorem publicBatchWrapper86_f1770 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 27) = a (.virt 9406) - a (.virt 17209) := by
  have c8258 := (publicBatchWrapper86_copies258 a h).2.2.1
  have c8259 := (publicBatchWrapper86_copies258 a h).2.2.2.1
  have c8260 := (publicBatchWrapper86_copies258 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_6
  simp only [← c8258, ← c8259, k3, ← c8260] at e_120_6
  have hr := e_120_6
  linear_combination hr

theorem publicBatchWrapper86_f1771 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 59) = a (.wire 48 47) * a (.wire 120 27) := by
  have c8261 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.1
  have c8262 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.1
  have c8263 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.1
  have e_119_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_14
  simp only [← c8261, ← c8262, ← c8263] at e_119_14
  have hr := e_119_14
  linear_combination hr

theorem publicBatchWrapper86_f1772 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 59) = a (.virt 200) := by
  have c8264 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.1
  exact c8264

theorem publicBatchWrapper86_f1773 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 31) = a (.virt 9407) - a (.virt 17210) := by
  have c8265 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.1
  have c8266 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8267 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_7
  simp only [← c8265, ← c8266, k3, ← c8267] at e_120_7
  have hr := e_120_7
  linear_combination hr

theorem publicBatchWrapper86_f1774 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 63) = a (.wire 48 47) * a (.wire 120 31) := by
  have c8268 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8269 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8270 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_15
  simp only [← c8268, ← c8269, ← c8270] at e_119_15
  have hr := e_119_15
  linear_combination hr

theorem publicBatchWrapper86_f1775 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 63) = a (.virt 200) := by
  have c8271 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8271

theorem publicBatchWrapper86_f1776 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 35) = a (.virt 9408) - a (.virt 17211) := by
  have c8272 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8273 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8274 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_8
  simp only [← c8272, ← c8273, k3, ← c8274] at e_120_8
  have hr := e_120_8
  linear_combination hr

theorem publicBatchWrapper86_f1777 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 67) = a (.wire 48 47) * a (.wire 120 35) := by
  have c8275 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8276 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8277 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_16
  simp only [← c8275, ← c8276, ← c8277] at e_119_16
  have hr := e_119_16
  linear_combination hr

theorem publicBatchWrapper86_f1778 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 67) = a (.virt 200) := by
  have c8278 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8278

theorem publicBatchWrapper86_f1779 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 39) = a (.virt 9409) - a (.virt 17212) := by
  have c8279 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8280 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8281 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_9
  simp only [← c8279, ← c8280, k3, ← c8281] at e_120_9
  have hr := e_120_9
  linear_combination hr

theorem publicBatchWrapper86_f1780 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 71) = a (.wire 48 47) * a (.wire 120 39) := by
  have c8282 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8283 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8284 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_119_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_17
  simp only [← c8282, ← c8283, ← c8284] at e_119_17
  have hr := e_119_17
  linear_combination hr

theorem publicBatchWrapper86_f1781 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 71) = a (.virt 200) := by
  have c8285 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8285

theorem publicBatchWrapper86_f1782 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 43) = a (.virt 9603) - a (.virt 17206) := by
  have c8286 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8287 := (publicBatchWrapper86_copies258 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8288 := (publicBatchWrapper86_copies259 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_10
  simp only [← c8286, ← c8287, k3, ← c8288] at e_120_10
  have hr := e_120_10
  linear_combination hr

theorem publicBatchWrapper86_f1783 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 75) = a (.wire 50 3) * a (.wire 120 43) := by
  have c8289 := (publicBatchWrapper86_copies259 a h).2.1
  have c8290 := (publicBatchWrapper86_copies259 a h).2.2.1
  have c8291 := (publicBatchWrapper86_copies259 a h).2.2.2.1
  have e_119_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_18
  simp only [← c8289, ← c8290, ← c8291] at e_119_18
  have hr := e_119_18
  linear_combination hr

theorem publicBatchWrapper86_f1784 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 75) = a (.virt 200) := by
  have c8292 := (publicBatchWrapper86_copies259 a h).2.2.2.2.1
  exact c8292

theorem publicBatchWrapper86_f1785 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 47) = a (.virt 9604) - a (.virt 17207) := by
  have c8293 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.1
  have c8294 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.1
  have c8295 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_11
  simp only [← c8293, ← c8294, k3, ← c8295] at e_120_11
  have hr := e_120_11
  linear_combination hr

theorem publicBatchWrapper86_f1786 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 79) = a (.wire 50 3) * a (.wire 120 47) := by
  have c8296 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.1
  have c8297 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.1
  have c8298 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_119_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row119 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_119_19
  simp only [← c8296, ← c8297, ← c8298] at e_119_19
  have hr := e_119_19
  linear_combination hr

theorem publicBatchWrapper86_f1787 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 119 79) = a (.virt 200) := by
  have c8299 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c8299

theorem publicBatchWrapper86_f1788 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 51) = a (.virt 9605) - a (.virt 17208) := by
  have c8300 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8301 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8302 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_12
  simp only [← c8300, ← c8301, k3, ← c8302] at e_120_12
  have hr := e_120_12
  linear_combination hr

theorem publicBatchWrapper86_f1789 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 3) = a (.wire 50 3) * a (.wire 120 51) := by
  have c8303 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8304 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8305 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_0
  simp only [← c8303, ← c8304, ← c8305] at e_121_0
  have hr := e_121_0
  linear_combination hr

theorem publicBatchWrapper86_f1790 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 3) = a (.virt 200) := by
  have c8306 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8306

theorem publicBatchWrapper86_f1791 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 55) = a (.virt 9606) - a (.virt 17209) := by
  have c8307 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8308 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8309 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_13
  simp only [← c8307, ← c8308, k3, ← c8309] at e_120_13
  have hr := e_120_13
  linear_combination hr

theorem publicBatchWrapper86_f1792 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 7) = a (.wire 50 3) * a (.wire 120 55) := by
  have c8310 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8311 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8312 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_1
  simp only [← c8310, ← c8311, ← c8312] at e_121_1
  have hr := e_121_1
  linear_combination hr

theorem publicBatchWrapper86_f1793 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 7) = a (.virt 200) := by
  have c8313 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8313

theorem publicBatchWrapper86_f1794 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 59) = a (.virt 9607) - a (.virt 17210) := by
  have c8314 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8315 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8316 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_14
  simp only [← c8314, ← c8315, k3, ← c8316] at e_120_14
  have hr := e_120_14
  linear_combination hr

theorem publicBatchWrapper86_f1795 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 11) = a (.wire 50 3) * a (.wire 120 59) := by
  have c8317 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8318 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8319 := (publicBatchWrapper86_copies259 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_121_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_2
  simp only [← c8317, ← c8318, ← c8319] at e_121_2
  have hr := e_121_2
  linear_combination hr

theorem publicBatchWrapper86_f1796 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 11) = a (.virt 200) := by
  have c8320 := (publicBatchWrapper86_copies260 a h).1
  exact c8320

theorem publicBatchWrapper86_f1797 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 63) = a (.virt 9608) - a (.virt 17211) := by
  have c8321 := (publicBatchWrapper86_copies260 a h).2.1
  have c8322 := (publicBatchWrapper86_copies260 a h).2.2.1
  have c8323 := (publicBatchWrapper86_copies260 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_15
  simp only [← c8321, ← c8322, k3, ← c8323] at e_120_15
  have hr := e_120_15
  linear_combination hr

theorem publicBatchWrapper86_f1798 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 15) = a (.wire 50 3) * a (.wire 120 63) := by
  have c8324 := (publicBatchWrapper86_copies260 a h).2.2.2.2.1
  have c8325 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.1
  have c8326 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.1
  have e_121_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_3
  simp only [← c8324, ← c8325, ← c8326] at e_121_3
  have hr := e_121_3
  linear_combination hr

theorem publicBatchWrapper86_f1799 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 15) = a (.virt 200) := by
  have c8327 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.1
  exact c8327

theorem publicBatchWrapper86_f1800 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 67) = a (.virt 9609) - a (.virt 17212) := by
  have c8328 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.1
  have c8329 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.1
  have c8330 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_16
  simp only [← c8328, ← c8329, k3, ← c8330] at e_120_16
  have hr := e_120_16
  linear_combination hr

theorem publicBatchWrapper86_f1801 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 19) = a (.wire 50 3) * a (.wire 120 67) := by
  have c8331 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8332 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8333 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_4
  simp only [← c8331, ← c8332, ← c8333] at e_121_4
  have hr := e_121_4
  linear_combination hr

theorem publicBatchWrapper86_f1802 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 19) = a (.virt 200) := by
  have c8334 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8334

theorem publicBatchWrapper86_f1803 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 71) = a (.virt 9803) - a (.virt 17206) := by
  have c8335 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8336 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8337 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_17
  simp only [← c8335, ← c8336, k3, ← c8337] at e_120_17
  have hr := e_120_17
  linear_combination hr

theorem publicBatchWrapper86_f1804 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 23) = a (.wire 50 39) * a (.wire 120 71) := by
  have c8338 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8339 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8340 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_5
  simp only [← c8338, ← c8339, ← c8340] at e_121_5
  have hr := e_121_5
  linear_combination hr

theorem publicBatchWrapper86_f1805 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 23) = a (.virt 200) := by
  have c8341 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8341

theorem publicBatchWrapper86_f1806 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 75) = a (.virt 9804) - a (.virt 17207) := by
  have c8342 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8343 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8344 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_18
  simp only [← c8342, ← c8343, k3, ← c8344] at e_120_18
  have hr := e_120_18
  linear_combination hr

theorem publicBatchWrapper86_f1807 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 27) = a (.wire 50 39) * a (.wire 120 75) := by
  have c8345 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8346 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8347 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_6
  simp only [← c8345, ← c8346, ← c8347] at e_121_6
  have hr := e_121_6
  linear_combination hr

theorem publicBatchWrapper86_f1808 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 27) = a (.virt 200) := by
  have c8348 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8348

theorem publicBatchWrapper86_f1809 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 120 79) = a (.virt 9805) - a (.virt 17208) := by
  have c8349 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8350 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8351 := (publicBatchWrapper86_copies260 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_120_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row120 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_120_19
  simp only [← c8349, ← c8350, k3, ← c8351] at e_120_19
  have hr := e_120_19
  linear_combination hr

theorem publicBatchWrapper86_f1810 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 31) = a (.wire 50 39) * a (.wire 120 79) := by
  have c8352 := (publicBatchWrapper86_copies261 a h).1
  have c8353 := (publicBatchWrapper86_copies261 a h).2.1
  have c8354 := (publicBatchWrapper86_copies261 a h).2.2.1
  have e_121_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_7
  simp only [← c8352, ← c8353, ← c8354] at e_121_7
  have hr := e_121_7
  linear_combination hr

theorem publicBatchWrapper86_f1811 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 31) = a (.virt 200) := by
  have c8355 := (publicBatchWrapper86_copies261 a h).2.2.2.1
  exact c8355

theorem publicBatchWrapper86_f1812 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 3) = a (.virt 9806) - a (.virt 17209) := by
  have c8356 := (publicBatchWrapper86_copies261 a h).2.2.2.2.1
  have c8357 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.1
  have c8358 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_0
  simp only [← c8356, ← c8357, k3, ← c8358] at e_122_0
  have hr := e_122_0
  linear_combination hr

theorem publicBatchWrapper86_f1813 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 35) = a (.wire 50 39) * a (.wire 122 3) := by
  have c8359 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.1
  have c8360 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.1
  have c8361 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.1
  have e_121_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_8
  simp only [← c8359, ← c8360, ← c8361] at e_121_8
  have hr := e_121_8
  linear_combination hr

theorem publicBatchWrapper86_f1814 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 35) = a (.virt 200) := by
  have c8362 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c8362

theorem publicBatchWrapper86_f1815 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 7) = a (.virt 9807) - a (.virt 17210) := by
  have c8363 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8364 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8365 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_1
  simp only [← c8363, ← c8364, k3, ← c8365] at e_122_1
  have hr := e_122_1
  linear_combination hr

theorem publicBatchWrapper86_f1816 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 39) = a (.wire 50 39) * a (.wire 122 7) := by
  have c8366 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8367 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8368 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_9
  simp only [← c8366, ← c8367, ← c8368] at e_121_9
  have hr := e_121_9
  linear_combination hr

theorem publicBatchWrapper86_f1817 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 39) = a (.virt 200) := by
  have c8369 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8369

theorem publicBatchWrapper86_f1818 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 11) = a (.virt 9808) - a (.virt 17211) := by
  have c8370 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8371 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8372 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_2
  simp only [← c8370, ← c8371, k3, ← c8372] at e_122_2
  have hr := e_122_2
  linear_combination hr

theorem publicBatchWrapper86_f1819 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 43) = a (.wire 50 39) * a (.wire 122 11) := by
  have c8373 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8374 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8375 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_10
  simp only [← c8373, ← c8374, ← c8375] at e_121_10
  have hr := e_121_10
  linear_combination hr

theorem publicBatchWrapper86_f1820 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 43) = a (.virt 200) := by
  have c8376 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8376

theorem publicBatchWrapper86_f1821 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 15) = a (.virt 9809) - a (.virt 17212) := by
  have c8377 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8378 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8379 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_3
  simp only [← c8377, ← c8378, k3, ← c8379] at e_122_3
  have hr := e_122_3
  linear_combination hr

theorem publicBatchWrapper86_f1822 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 47) = a (.wire 50 39) * a (.wire 122 15) := by
  have c8380 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8381 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8382 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_11
  simp only [← c8380, ← c8381, ← c8382] at e_121_11
  have hr := e_121_11
  linear_combination hr

theorem publicBatchWrapper86_f1823 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 47) = a (.virt 200) := by
  have c8383 := (publicBatchWrapper86_copies261 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c8383

theorem publicBatchWrapper86_f1824 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 19) = a (.virt 10003) - a (.virt 17206) := by
  have c8384 := (publicBatchWrapper86_copies262 a h).1
  have c8385 := (publicBatchWrapper86_copies262 a h).2.1
  have c8386 := (publicBatchWrapper86_copies262 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_4
  simp only [← c8384, ← c8385, k3, ← c8386] at e_122_4
  have hr := e_122_4
  linear_combination hr

theorem publicBatchWrapper86_f1825 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 51) = a (.wire 50 75) * a (.wire 122 19) := by
  have c8387 := (publicBatchWrapper86_copies262 a h).2.2.2.1
  have c8388 := (publicBatchWrapper86_copies262 a h).2.2.2.2.1
  have c8389 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.1
  have e_121_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_12
  simp only [← c8387, ← c8388, ← c8389] at e_121_12
  have hr := e_121_12
  linear_combination hr

theorem publicBatchWrapper86_f1826 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 51) = a (.virt 200) := by
  have c8390 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.1
  exact c8390

theorem publicBatchWrapper86_f1827 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 23) = a (.virt 10004) - a (.virt 17207) := by
  have c8391 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.1
  have c8392 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.1
  have c8393 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_5
  simp only [← c8391, ← c8392, k3, ← c8393] at e_122_5
  have hr := e_122_5
  linear_combination hr

theorem publicBatchWrapper86_f1828 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 55) = a (.wire 50 75) * a (.wire 122 23) := by
  have c8394 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8395 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8396 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_13
  simp only [← c8394, ← c8395, ← c8396] at e_121_13
  have hr := e_121_13
  linear_combination hr

theorem publicBatchWrapper86_f1829 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 55) = a (.virt 200) := by
  have c8397 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8397

theorem publicBatchWrapper86_f1830 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 27) = a (.virt 10005) - a (.virt 17208) := by
  have c8398 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8399 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8400 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_6
  simp only [← c8398, ← c8399, k3, ← c8400] at e_122_6
  have hr := e_122_6
  linear_combination hr

theorem publicBatchWrapper86_f1831 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 59) = a (.wire 50 75) * a (.wire 122 27) := by
  have c8401 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8402 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8403 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_14
  simp only [← c8401, ← c8402, ← c8403] at e_121_14
  have hr := e_121_14
  linear_combination hr

theorem publicBatchWrapper86_f1832 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 59) = a (.virt 200) := by
  have c8404 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8404

theorem publicBatchWrapper86_f1833 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 31) = a (.virt 10006) - a (.virt 17209) := by
  have c8405 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8406 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8407 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_7
  simp only [← c8405, ← c8406, k3, ← c8407] at e_122_7
  have hr := e_122_7
  linear_combination hr

theorem publicBatchWrapper86_f1834 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 63) = a (.wire 50 75) * a (.wire 122 31) := by
  have c8408 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8409 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8410 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_15
  simp only [← c8408, ← c8409, ← c8410] at e_121_15
  have hr := e_121_15
  linear_combination hr

theorem publicBatchWrapper86_f1835 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 63) = a (.virt 200) := by
  have c8411 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8411

theorem publicBatchWrapper86_f1836 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 35) = a (.virt 10007) - a (.virt 17210) := by
  have c8412 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8413 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8414 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_8
  simp only [← c8412, ← c8413, k3, ← c8414] at e_122_8
  have hr := e_122_8
  linear_combination hr

theorem publicBatchWrapper86_f1837 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 67) = a (.wire 50 75) * a (.wire 122 35) := by
  have c8415 := (publicBatchWrapper86_copies262 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8416 := (publicBatchWrapper86_copies263 a h).1
  have c8417 := (publicBatchWrapper86_copies263 a h).2.1
  have e_121_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_16
  simp only [← c8415, ← c8416, ← c8417] at e_121_16
  have hr := e_121_16
  linear_combination hr

theorem publicBatchWrapper86_f1838 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 67) = a (.virt 200) := by
  have c8418 := (publicBatchWrapper86_copies263 a h).2.2.1
  exact c8418

theorem publicBatchWrapper86_f1839 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 39) = a (.virt 10008) - a (.virt 17211) := by
  have c8419 := (publicBatchWrapper86_copies263 a h).2.2.2.1
  have c8420 := (publicBatchWrapper86_copies263 a h).2.2.2.2.1
  have c8421 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_9
  simp only [← c8419, ← c8420, k3, ← c8421] at e_122_9
  have hr := e_122_9
  linear_combination hr

theorem publicBatchWrapper86_f1840 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 71) = a (.wire 50 75) * a (.wire 122 39) := by
  have c8422 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.1
  have c8423 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.1
  have c8424 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.1
  have e_121_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_17
  simp only [← c8422, ← c8423, ← c8424] at e_121_17
  have hr := e_121_17
  linear_combination hr

theorem publicBatchWrapper86_f1841 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 71) = a (.virt 200) := by
  have c8425 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.1
  exact c8425

theorem publicBatchWrapper86_f1842 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 43) = a (.virt 10009) - a (.virt 17212) := by
  have c8426 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8427 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8428 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_10
  simp only [← c8426, ← c8427, k3, ← c8428] at e_122_10
  have hr := e_122_10
  linear_combination hr

theorem publicBatchWrapper86_f1843 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 75) = a (.wire 50 75) * a (.wire 122 43) := by
  have c8429 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8430 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8431 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_18
  simp only [← c8429, ← c8430, ← c8431] at e_121_18
  have hr := e_121_18
  linear_combination hr

theorem publicBatchWrapper86_f1844 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 75) = a (.virt 200) := by
  have c8432 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8432

theorem publicBatchWrapper86_f1845 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 47) = a (.virt 10203) - a (.virt 17206) := by
  have c8433 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8434 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8435 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_11
  simp only [← c8433, ← c8434, k3, ← c8435] at e_122_11
  have hr := e_122_11
  linear_combination hr

theorem publicBatchWrapper86_f1846 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 79) = a (.wire 52 31) * a (.wire 122 47) := by
  have c8436 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8437 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8438 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_121_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row121 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_121_19
  simp only [← c8436, ← c8437, ← c8438] at e_121_19
  have hr := e_121_19
  linear_combination hr

theorem publicBatchWrapper86_f1847 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 121 79) = a (.virt 200) := by
  have c8439 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8439

theorem publicBatchWrapper86_f1848 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 51) = a (.virt 10204) - a (.virt 17207) := by
  have c8440 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8441 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8442 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_12
  simp only [← c8440, ← c8441, k3, ← c8442] at e_122_12
  have hr := e_122_12
  linear_combination hr

theorem publicBatchWrapper86_f1849 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 3) = a (.wire 52 31) * a (.wire 122 51) := by
  have c8443 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8444 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8445 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_0
  simp only [← c8443, ← c8444, ← c8445] at e_123_0
  have hr := e_123_0
  linear_combination hr

theorem publicBatchWrapper86_f1850 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 3) = a (.virt 200) := by
  have c8446 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8446

theorem publicBatchWrapper86_f1851 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 55) = a (.virt 10205) - a (.virt 17208) := by
  have c8447 := (publicBatchWrapper86_copies263 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8448 := (publicBatchWrapper86_copies264 a h).1
  have c8449 := (publicBatchWrapper86_copies264 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_13
  simp only [← c8447, ← c8448, k3, ← c8449] at e_122_13
  have hr := e_122_13
  linear_combination hr

theorem publicBatchWrapper86_f1852 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 7) = a (.wire 52 31) * a (.wire 122 55) := by
  have c8450 := (publicBatchWrapper86_copies264 a h).2.2.1
  have c8451 := (publicBatchWrapper86_copies264 a h).2.2.2.1
  have c8452 := (publicBatchWrapper86_copies264 a h).2.2.2.2.1
  have e_123_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_1
  simp only [← c8450, ← c8451, ← c8452] at e_123_1
  have hr := e_123_1
  linear_combination hr

theorem publicBatchWrapper86_f1853 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 7) = a (.virt 200) := by
  have c8453 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.1
  exact c8453

theorem publicBatchWrapper86_f1854 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 59) = a (.virt 10206) - a (.virt 17209) := by
  have c8454 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.1
  have c8455 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.1
  have c8456 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_14
  simp only [← c8454, ← c8455, k3, ← c8456] at e_122_14
  have hr := e_122_14
  linear_combination hr

theorem publicBatchWrapper86_f1855 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 11) = a (.wire 52 31) * a (.wire 122 59) := by
  have c8457 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.1
  have c8458 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8459 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_2
  simp only [← c8457, ← c8458, ← c8459] at e_123_2
  have hr := e_123_2
  linear_combination hr

theorem publicBatchWrapper86_f1856 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 11) = a (.virt 200) := by
  have c8460 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8460

theorem publicBatchWrapper86_f1857 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 63) = a (.virt 10207) - a (.virt 17210) := by
  have c8461 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8462 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8463 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_15
  simp only [← c8461, ← c8462, k3, ← c8463] at e_122_15
  have hr := e_122_15
  linear_combination hr

theorem publicBatchWrapper86_f1858 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 15) = a (.wire 52 31) * a (.wire 122 63) := by
  have c8464 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8465 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8466 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_3
  simp only [← c8464, ← c8465, ← c8466] at e_123_3
  have hr := e_123_3
  linear_combination hr

theorem publicBatchWrapper86_f1859 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 15) = a (.virt 200) := by
  have c8467 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8467

theorem publicBatchWrapper86_f1860 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 67) = a (.virt 10208) - a (.virt 17211) := by
  have c8468 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8469 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8470 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_16
  simp only [← c8468, ← c8469, k3, ← c8470] at e_122_16
  have hr := e_122_16
  linear_combination hr

theorem publicBatchWrapper86_f1861 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 19) = a (.wire 52 31) * a (.wire 122 67) := by
  have c8471 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8472 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8473 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_4
  simp only [← c8471, ← c8472, ← c8473] at e_123_4
  have hr := e_123_4
  linear_combination hr

theorem publicBatchWrapper86_f1862 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 19) = a (.virt 200) := by
  have c8474 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8474

theorem publicBatchWrapper86_f1863 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 71) = a (.virt 10209) - a (.virt 17212) := by
  have c8475 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8476 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8477 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_17
  simp only [← c8475, ← c8476, k3, ← c8477] at e_122_17
  have hr := e_122_17
  linear_combination hr

theorem publicBatchWrapper86_f1864 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 23) = a (.wire 52 31) * a (.wire 122 71) := by
  have c8478 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8479 := (publicBatchWrapper86_copies264 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8480 := (publicBatchWrapper86_copies265 a h).1
  have e_123_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_5
  simp only [← c8478, ← c8479, ← c8480] at e_123_5
  have hr := e_123_5
  linear_combination hr

theorem publicBatchWrapper86_f1865 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 23) = a (.virt 200) := by
  have c8481 := (publicBatchWrapper86_copies265 a h).2.1
  exact c8481

theorem publicBatchWrapper86_f1866 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 75) = a (.virt 10403) - a (.virt 17206) := by
  have c8482 := (publicBatchWrapper86_copies265 a h).2.2.1
  have c8483 := (publicBatchWrapper86_copies265 a h).2.2.2.1
  have c8484 := (publicBatchWrapper86_copies265 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_18
  simp only [← c8482, ← c8483, k3, ← c8484] at e_122_18
  have hr := e_122_18
  linear_combination hr

theorem publicBatchWrapper86_f1867 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 27) = a (.wire 52 67) * a (.wire 122 75) := by
  have c8485 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.1
  have c8486 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.1
  have c8487 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.1
  have e_123_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_6
  simp only [← c8485, ← c8486, ← c8487] at e_123_6
  have hr := e_123_6
  linear_combination hr

theorem publicBatchWrapper86_f1868 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 27) = a (.virt 200) := by
  have c8488 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.1
  exact c8488

theorem publicBatchWrapper86_f1869 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 122 79) = a (.virt 10404) - a (.virt 17207) := by
  have c8489 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.1
  have c8490 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8491 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_122_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row122 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_122_19
  simp only [← c8489, ← c8490, k3, ← c8491] at e_122_19
  have hr := e_122_19
  linear_combination hr

theorem publicBatchWrapper86_f1870 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 31) = a (.wire 52 67) * a (.wire 122 79) := by
  have c8492 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8493 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8494 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_7
  simp only [← c8492, ← c8493, ← c8494] at e_123_7
  have hr := e_123_7
  linear_combination hr

theorem publicBatchWrapper86_f1871 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 31) = a (.virt 200) := by
  have c8495 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8495

theorem publicBatchWrapper86_f1872 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 3) = a (.virt 10405) - a (.virt 17208) := by
  have c8496 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8497 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8498 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_0
  simp only [← c8496, ← c8497, k3, ← c8498] at e_124_0
  have hr := e_124_0
  linear_combination hr

theorem publicBatchWrapper86_f1873 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 35) = a (.wire 52 67) * a (.wire 124 3) := by
  have c8499 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8500 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8501 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_8
  simp only [← c8499, ← c8500, ← c8501] at e_123_8
  have hr := e_123_8
  linear_combination hr

theorem publicBatchWrapper86_f1874 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 35) = a (.virt 200) := by
  have c8502 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8502

theorem publicBatchWrapper86_f1875 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 7) = a (.virt 10406) - a (.virt 17209) := by
  have c8503 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8504 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8505 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_1
  simp only [← c8503, ← c8504, k3, ← c8505] at e_124_1
  have hr := e_124_1
  linear_combination hr

theorem publicBatchWrapper86_f1876 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 39) = a (.wire 52 67) * a (.wire 124 7) := by
  have c8506 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8507 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8508 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_9
  simp only [← c8506, ← c8507, ← c8508] at e_123_9
  have hr := e_123_9
  linear_combination hr

theorem publicBatchWrapper86_f1877 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 39) = a (.virt 200) := by
  have c8509 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8509

theorem publicBatchWrapper86_f1878 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 11) = a (.virt 10407) - a (.virt 17210) := by
  have c8510 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8511 := (publicBatchWrapper86_copies265 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8512 := (publicBatchWrapper86_copies266 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_2
  simp only [← c8510, ← c8511, k3, ← c8512] at e_124_2
  have hr := e_124_2
  linear_combination hr

theorem publicBatchWrapper86_f1879 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 43) = a (.wire 52 67) * a (.wire 124 11) := by
  have c8513 := (publicBatchWrapper86_copies266 a h).2.1
  have c8514 := (publicBatchWrapper86_copies266 a h).2.2.1
  have c8515 := (publicBatchWrapper86_copies266 a h).2.2.2.1
  have e_123_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_10
  simp only [← c8513, ← c8514, ← c8515] at e_123_10
  have hr := e_123_10
  linear_combination hr

theorem publicBatchWrapper86_f1880 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 43) = a (.virt 200) := by
  have c8516 := (publicBatchWrapper86_copies266 a h).2.2.2.2.1
  exact c8516

theorem publicBatchWrapper86_f1881 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 15) = a (.virt 10408) - a (.virt 17211) := by
  have c8517 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.1
  have c8518 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.1
  have c8519 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_3
  simp only [← c8517, ← c8518, k3, ← c8519] at e_124_3
  have hr := e_124_3
  linear_combination hr

theorem publicBatchWrapper86_f1882 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 47) = a (.wire 52 67) * a (.wire 124 15) := by
  have c8520 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.1
  have c8521 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.1
  have c8522 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_123_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_11
  simp only [← c8520, ← c8521, ← c8522] at e_123_11
  have hr := e_123_11
  linear_combination hr

theorem publicBatchWrapper86_f1883 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 47) = a (.virt 200) := by
  have c8523 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c8523

theorem publicBatchWrapper86_f1884 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 19) = a (.virt 10409) - a (.virt 17212) := by
  have c8524 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8525 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8526 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_4
  simp only [← c8524, ← c8525, k3, ← c8526] at e_124_4
  have hr := e_124_4
  linear_combination hr

theorem publicBatchWrapper86_f1885 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 51) = a (.wire 52 67) * a (.wire 124 19) := by
  have c8527 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8528 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8529 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_12
  simp only [← c8527, ← c8528, ← c8529] at e_123_12
  have hr := e_123_12
  linear_combination hr

theorem publicBatchWrapper86_f1886 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 51) = a (.virt 200) := by
  have c8530 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8530

theorem publicBatchWrapper86_f1887 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 23) = a (.virt 10603) - a (.virt 17206) := by
  have c8531 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8532 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8533 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_5
  simp only [← c8531, ← c8532, k3, ← c8533] at e_124_5
  have hr := e_124_5
  linear_combination hr

theorem publicBatchWrapper86_f1888 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 55) = a (.wire 55 23) * a (.wire 124 23) := by
  have c8534 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8535 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8536 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_13
  simp only [← c8534, ← c8535, ← c8536] at e_123_13
  have hr := e_123_13
  linear_combination hr

theorem publicBatchWrapper86_f1889 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 55) = a (.virt 200) := by
  have c8537 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8537

theorem publicBatchWrapper86_f1890 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 27) = a (.virt 10604) - a (.virt 17207) := by
  have c8538 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8539 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8540 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_6
  simp only [← c8538, ← c8539, k3, ← c8540] at e_124_6
  have hr := e_124_6
  linear_combination hr

theorem publicBatchWrapper86_f1891 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 59) = a (.wire 55 23) * a (.wire 124 27) := by
  have c8541 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8542 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8543 := (publicBatchWrapper86_copies266 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_123_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_14
  simp only [← c8541, ← c8542, ← c8543] at e_123_14
  have hr := e_123_14
  linear_combination hr

theorem publicBatchWrapper86_f1892 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 59) = a (.virt 200) := by
  have c8544 := (publicBatchWrapper86_copies267 a h).1
  exact c8544

theorem publicBatchWrapper86_f1893 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 31) = a (.virt 10605) - a (.virt 17208) := by
  have c8545 := (publicBatchWrapper86_copies267 a h).2.1
  have c8546 := (publicBatchWrapper86_copies267 a h).2.2.1
  have c8547 := (publicBatchWrapper86_copies267 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_7
  simp only [← c8545, ← c8546, k3, ← c8547] at e_124_7
  have hr := e_124_7
  linear_combination hr

theorem publicBatchWrapper86_f1894 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 63) = a (.wire 55 23) * a (.wire 124 31) := by
  have c8548 := (publicBatchWrapper86_copies267 a h).2.2.2.2.1
  have c8549 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.1
  have c8550 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.1
  have e_123_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_15
  simp only [← c8548, ← c8549, ← c8550] at e_123_15
  have hr := e_123_15
  linear_combination hr

theorem publicBatchWrapper86_f1895 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 63) = a (.virt 200) := by
  have c8551 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.1
  exact c8551

theorem publicBatchWrapper86_f1896 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 35) = a (.virt 10606) - a (.virt 17209) := by
  have c8552 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.1
  have c8553 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.1
  have c8554 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_8
  simp only [← c8552, ← c8553, k3, ← c8554] at e_124_8
  have hr := e_124_8
  linear_combination hr

theorem publicBatchWrapper86_f1897 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 67) = a (.wire 55 23) * a (.wire 124 35) := by
  have c8555 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8556 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8557 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_16
  simp only [← c8555, ← c8556, ← c8557] at e_123_16
  have hr := e_123_16
  linear_combination hr

theorem publicBatchWrapper86_f1898 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 67) = a (.virt 200) := by
  have c8558 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8558

theorem publicBatchWrapper86_f1899 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 39) = a (.virt 10607) - a (.virt 17210) := by
  have c8559 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8560 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8561 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_9
  simp only [← c8559, ← c8560, k3, ← c8561] at e_124_9
  have hr := e_124_9
  linear_combination hr

theorem publicBatchWrapper86_f1900 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 71) = a (.wire 55 23) * a (.wire 124 39) := by
  have c8562 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8563 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8564 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_17
  simp only [← c8562, ← c8563, ← c8564] at e_123_17
  have hr := e_123_17
  linear_combination hr

theorem publicBatchWrapper86_f1901 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 71) = a (.virt 200) := by
  have c8565 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8565

theorem publicBatchWrapper86_f1902 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 43) = a (.virt 10608) - a (.virt 17211) := by
  have c8566 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8567 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8568 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_10
  simp only [← c8566, ← c8567, k3, ← c8568] at e_124_10
  have hr := e_124_10
  linear_combination hr

theorem publicBatchWrapper86_f1903 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 75) = a (.wire 55 23) * a (.wire 124 43) := by
  have c8569 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8570 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8571 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_123_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_18
  simp only [← c8569, ← c8570, ← c8571] at e_123_18
  have hr := e_123_18
  linear_combination hr

theorem publicBatchWrapper86_f1904 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 75) = a (.virt 200) := by
  have c8572 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8572

theorem publicBatchWrapper86_f1905 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 47) = a (.virt 10609) - a (.virt 17212) := by
  have c8573 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8574 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8575 := (publicBatchWrapper86_copies267 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_11
  simp only [← c8573, ← c8574, k3, ← c8575] at e_124_11
  have hr := e_124_11
  linear_combination hr

theorem publicBatchWrapper86_f1906 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 79) = a (.wire 55 23) * a (.wire 124 47) := by
  have c8576 := (publicBatchWrapper86_copies268 a h).1
  have c8577 := (publicBatchWrapper86_copies268 a h).2.1
  have c8578 := (publicBatchWrapper86_copies268 a h).2.2.1
  have e_123_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row123 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_123_19
  simp only [← c8576, ← c8577, ← c8578] at e_123_19
  have hr := e_123_19
  linear_combination hr

theorem publicBatchWrapper86_f1907 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 123 79) = a (.virt 200) := by
  have c8579 := (publicBatchWrapper86_copies268 a h).2.2.2.1
  exact c8579

theorem publicBatchWrapper86_f1908 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 51) = a (.virt 10803) - a (.virt 17206) := by
  have c8580 := (publicBatchWrapper86_copies268 a h).2.2.2.2.1
  have c8581 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.1
  have c8582 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_12
  simp only [← c8580, ← c8581, k3, ← c8582] at e_124_12
  have hr := e_124_12
  linear_combination hr

theorem publicBatchWrapper86_f1909 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 3) = a (.wire 55 59) * a (.wire 124 51) := by
  have c8583 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.1
  have c8584 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.1
  have c8585 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.1
  have e_125_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_0
  simp only [← c8583, ← c8584, ← c8585] at e_125_0
  have hr := e_125_0
  linear_combination hr

theorem publicBatchWrapper86_f1910 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 3) = a (.virt 200) := by
  have c8586 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c8586

theorem publicBatchWrapper86_f1911 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 55) = a (.virt 10804) - a (.virt 17207) := by
  have c8587 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8588 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8589 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_13
  simp only [← c8587, ← c8588, k3, ← c8589] at e_124_13
  have hr := e_124_13
  linear_combination hr

theorem publicBatchWrapper86_f1912 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 7) = a (.wire 55 59) * a (.wire 124 55) := by
  have c8590 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8591 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8592 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_1
  simp only [← c8590, ← c8591, ← c8592] at e_125_1
  have hr := e_125_1
  linear_combination hr

theorem publicBatchWrapper86_f1913 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 7) = a (.virt 200) := by
  have c8593 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8593

theorem publicBatchWrapper86_f1914 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 59) = a (.virt 10805) - a (.virt 17208) := by
  have c8594 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8595 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8596 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_14
  simp only [← c8594, ← c8595, k3, ← c8596] at e_124_14
  have hr := e_124_14
  linear_combination hr

theorem publicBatchWrapper86_f1915 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 11) = a (.wire 55 59) * a (.wire 124 59) := by
  have c8597 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8598 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8599 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_2
  simp only [← c8597, ← c8598, ← c8599] at e_125_2
  have hr := e_125_2
  linear_combination hr

theorem publicBatchWrapper86_f1916 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 11) = a (.virt 200) := by
  have c8600 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8600

theorem publicBatchWrapper86_f1917 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 63) = a (.virt 10806) - a (.virt 17209) := by
  have c8601 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8602 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8603 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_15
  simp only [← c8601, ← c8602, k3, ← c8603] at e_124_15
  have hr := e_124_15
  linear_combination hr

theorem publicBatchWrapper86_f1918 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 15) = a (.wire 55 59) * a (.wire 124 63) := by
  have c8604 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8605 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8606 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_3
  simp only [← c8604, ← c8605, ← c8606] at e_125_3
  have hr := e_125_3
  linear_combination hr

theorem publicBatchWrapper86_f1919 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 15) = a (.virt 200) := by
  have c8607 := (publicBatchWrapper86_copies268 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c8607

theorem publicBatchWrapper86_f1920 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 67) = a (.virt 10807) - a (.virt 17210) := by
  have c8608 := (publicBatchWrapper86_copies269 a h).1
  have c8609 := (publicBatchWrapper86_copies269 a h).2.1
  have c8610 := (publicBatchWrapper86_copies269 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_16
  simp only [← c8608, ← c8609, k3, ← c8610] at e_124_16
  have hr := e_124_16
  linear_combination hr

theorem publicBatchWrapper86_f1921 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 19) = a (.wire 55 59) * a (.wire 124 67) := by
  have c8611 := (publicBatchWrapper86_copies269 a h).2.2.2.1
  have c8612 := (publicBatchWrapper86_copies269 a h).2.2.2.2.1
  have c8613 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.1
  have e_125_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_4
  simp only [← c8611, ← c8612, ← c8613] at e_125_4
  have hr := e_125_4
  linear_combination hr

theorem publicBatchWrapper86_f1922 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 19) = a (.virt 200) := by
  have c8614 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.1
  exact c8614

theorem publicBatchWrapper86_f1923 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 71) = a (.virt 10808) - a (.virt 17211) := by
  have c8615 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.1
  have c8616 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.1
  have c8617 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_17
  simp only [← c8615, ← c8616, k3, ← c8617] at e_124_17
  have hr := e_124_17
  linear_combination hr

theorem publicBatchWrapper86_f1924 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 23) = a (.wire 55 59) * a (.wire 124 71) := by
  have c8618 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8619 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8620 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_5
  simp only [← c8618, ← c8619, ← c8620] at e_125_5
  have hr := e_125_5
  linear_combination hr

theorem publicBatchWrapper86_f1925 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 23) = a (.virt 200) := by
  have c8621 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8621

theorem publicBatchWrapper86_f1926 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 75) = a (.virt 10809) - a (.virt 17212) := by
  have c8622 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8623 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8624 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_18
  simp only [← c8622, ← c8623, k3, ← c8624] at e_124_18
  have hr := e_124_18
  linear_combination hr

theorem publicBatchWrapper86_f1927 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 27) = a (.wire 55 59) * a (.wire 124 75) := by
  have c8625 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8626 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8627 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_6
  simp only [← c8625, ← c8626, ← c8627] at e_125_6
  have hr := e_125_6
  linear_combination hr

theorem publicBatchWrapper86_f1928 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 27) = a (.virt 200) := by
  have c8628 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8628

theorem publicBatchWrapper86_f1929 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 124 79) = a (.virt 11003) - a (.virt 17206) := by
  have c8629 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8630 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8631 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_124_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row124 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_124_19
  simp only [← c8629, ← c8630, k3, ← c8631] at e_124_19
  have hr := e_124_19
  linear_combination hr

theorem publicBatchWrapper86_f1930 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 31) = a (.wire 57 15) * a (.wire 124 79) := by
  have c8632 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8633 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8634 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_7
  simp only [← c8632, ← c8633, ← c8634] at e_125_7
  have hr := e_125_7
  linear_combination hr

theorem publicBatchWrapper86_f1931 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 31) = a (.virt 200) := by
  have c8635 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8635

theorem publicBatchWrapper86_f1932 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 3) = a (.virt 11004) - a (.virt 17207) := by
  have c8636 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8637 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8638 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_0
  simp only [← c8636, ← c8637, k3, ← c8638] at e_126_0
  have hr := e_126_0
  linear_combination hr

theorem publicBatchWrapper86_f1933 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 35) = a (.wire 57 15) * a (.wire 126 3) := by
  have c8639 := (publicBatchWrapper86_copies269 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8640 := (publicBatchWrapper86_copies270 a h).1
  have c8641 := (publicBatchWrapper86_copies270 a h).2.1
  have e_125_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_8
  simp only [← c8639, ← c8640, ← c8641] at e_125_8
  have hr := e_125_8
  linear_combination hr

theorem publicBatchWrapper86_f1934 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 35) = a (.virt 200) := by
  have c8642 := (publicBatchWrapper86_copies270 a h).2.2.1
  exact c8642

theorem publicBatchWrapper86_f1935 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 7) = a (.virt 11005) - a (.virt 17208) := by
  have c8643 := (publicBatchWrapper86_copies270 a h).2.2.2.1
  have c8644 := (publicBatchWrapper86_copies270 a h).2.2.2.2.1
  have c8645 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_1
  simp only [← c8643, ← c8644, k3, ← c8645] at e_126_1
  have hr := e_126_1
  linear_combination hr

theorem publicBatchWrapper86_f1936 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 39) = a (.wire 57 15) * a (.wire 126 7) := by
  have c8646 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.1
  have c8647 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.1
  have c8648 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.1
  have e_125_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_9
  simp only [← c8646, ← c8647, ← c8648] at e_125_9
  have hr := e_125_9
  linear_combination hr

theorem publicBatchWrapper86_f1937 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 39) = a (.virt 200) := by
  have c8649 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.1
  exact c8649

theorem publicBatchWrapper86_f1938 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 11) = a (.virt 11006) - a (.virt 17209) := by
  have c8650 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8651 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8652 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_2
  simp only [← c8650, ← c8651, k3, ← c8652] at e_126_2
  have hr := e_126_2
  linear_combination hr

theorem publicBatchWrapper86_f1939 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 43) = a (.wire 57 15) * a (.wire 126 11) := by
  have c8653 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8654 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8655 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_10
  simp only [← c8653, ← c8654, ← c8655] at e_125_10
  have hr := e_125_10
  linear_combination hr

theorem publicBatchWrapper86_f1940 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 43) = a (.virt 200) := by
  have c8656 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8656

theorem publicBatchWrapper86_f1941 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 15) = a (.virt 11007) - a (.virt 17210) := by
  have c8657 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8658 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8659 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_3
  simp only [← c8657, ← c8658, k3, ← c8659] at e_126_3
  have hr := e_126_3
  linear_combination hr

theorem publicBatchWrapper86_f1942 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 47) = a (.wire 57 15) * a (.wire 126 15) := by
  have c8660 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8661 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8662 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_11
  simp only [← c8660, ← c8661, ← c8662] at e_125_11
  have hr := e_125_11
  linear_combination hr

theorem publicBatchWrapper86_f1943 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 47) = a (.virt 200) := by
  have c8663 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8663

theorem publicBatchWrapper86_f1944 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 19) = a (.virt 11008) - a (.virt 17211) := by
  have c8664 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8665 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8666 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_4
  simp only [← c8664, ← c8665, k3, ← c8666] at e_126_4
  have hr := e_126_4
  linear_combination hr

theorem publicBatchWrapper86_f1945 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 51) = a (.wire 57 15) * a (.wire 126 19) := by
  have c8667 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8668 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8669 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_12
  simp only [← c8667, ← c8668, ← c8669] at e_125_12
  have hr := e_125_12
  linear_combination hr

theorem publicBatchWrapper86_f1946 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 51) = a (.virt 200) := by
  have c8670 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8670

theorem publicBatchWrapper86_f1947 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 23) = a (.virt 11009) - a (.virt 17212) := by
  have c8671 := (publicBatchWrapper86_copies270 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8672 := (publicBatchWrapper86_copies271 a h).1
  have c8673 := (publicBatchWrapper86_copies271 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_5
  simp only [← c8671, ← c8672, k3, ← c8673] at e_126_5
  have hr := e_126_5
  linear_combination hr

theorem publicBatchWrapper86_f1948 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 55) = a (.wire 57 15) * a (.wire 126 23) := by
  have c8674 := (publicBatchWrapper86_copies271 a h).2.2.1
  have c8675 := (publicBatchWrapper86_copies271 a h).2.2.2.1
  have c8676 := (publicBatchWrapper86_copies271 a h).2.2.2.2.1
  have e_125_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_13
  simp only [← c8674, ← c8675, ← c8676] at e_125_13
  have hr := e_125_13
  linear_combination hr

theorem publicBatchWrapper86_f1949 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 55) = a (.virt 200) := by
  have c8677 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.1
  exact c8677

theorem publicBatchWrapper86_f1950 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 27) = a (.virt 11203) - a (.virt 17206) := by
  have c8678 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.1
  have c8679 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.1
  have c8680 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_6
  simp only [← c8678, ← c8679, k3, ← c8680] at e_126_6
  have hr := e_126_6
  linear_combination hr

theorem publicBatchWrapper86_f1951 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 59) = a (.wire 57 51) * a (.wire 126 27) := by
  have c8681 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.1
  have c8682 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8683 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_14
  simp only [← c8681, ← c8682, ← c8683] at e_125_14
  have hr := e_125_14
  linear_combination hr

theorem publicBatchWrapper86_f1952 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 59) = a (.virt 200) := by
  have c8684 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8684

theorem publicBatchWrapper86_f1953 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 31) = a (.virt 11204) - a (.virt 17207) := by
  have c8685 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8686 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8687 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_7
  simp only [← c8685, ← c8686, k3, ← c8687] at e_126_7
  have hr := e_126_7
  linear_combination hr

theorem publicBatchWrapper86_f1954 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 63) = a (.wire 57 51) * a (.wire 126 31) := by
  have c8688 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8689 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8690 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_15
  simp only [← c8688, ← c8689, ← c8690] at e_125_15
  have hr := e_125_15
  linear_combination hr

theorem publicBatchWrapper86_f1955 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 63) = a (.virt 200) := by
  have c8691 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8691

theorem publicBatchWrapper86_f1956 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 35) = a (.virt 11205) - a (.virt 17208) := by
  have c8692 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8693 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8694 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_8
  simp only [← c8692, ← c8693, k3, ← c8694] at e_126_8
  have hr := e_126_8
  linear_combination hr

theorem publicBatchWrapper86_f1957 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 67) = a (.wire 57 51) * a (.wire 126 35) := by
  have c8695 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8696 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8697 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_16
  simp only [← c8695, ← c8696, ← c8697] at e_125_16
  have hr := e_125_16
  linear_combination hr

theorem publicBatchWrapper86_f1958 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 67) = a (.virt 200) := by
  have c8698 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8698

theorem publicBatchWrapper86_f1959 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 39) = a (.virt 11206) - a (.virt 17209) := by
  have c8699 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8700 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8701 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_9
  simp only [← c8699, ← c8700, k3, ← c8701] at e_126_9
  have hr := e_126_9
  linear_combination hr

theorem publicBatchWrapper86_f1960 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 71) = a (.wire 57 51) * a (.wire 126 39) := by
  have c8702 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8703 := (publicBatchWrapper86_copies271 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8704 := (publicBatchWrapper86_copies272 a h).1
  have e_125_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_17
  simp only [← c8702, ← c8703, ← c8704] at e_125_17
  have hr := e_125_17
  linear_combination hr

theorem publicBatchWrapper86_f1961 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 71) = a (.virt 200) := by
  have c8705 := (publicBatchWrapper86_copies272 a h).2.1
  exact c8705

theorem publicBatchWrapper86_f1962 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 43) = a (.virt 11207) - a (.virt 17210) := by
  have c8706 := (publicBatchWrapper86_copies272 a h).2.2.1
  have c8707 := (publicBatchWrapper86_copies272 a h).2.2.2.1
  have c8708 := (publicBatchWrapper86_copies272 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_10
  simp only [← c8706, ← c8707, k3, ← c8708] at e_126_10
  have hr := e_126_10
  linear_combination hr

theorem publicBatchWrapper86_f1963 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 75) = a (.wire 57 51) * a (.wire 126 43) := by
  have c8709 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.1
  have c8710 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.1
  have c8711 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.1
  have e_125_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_18
  simp only [← c8709, ← c8710, ← c8711] at e_125_18
  have hr := e_125_18
  linear_combination hr

theorem publicBatchWrapper86_f1964 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 75) = a (.virt 200) := by
  have c8712 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.1
  exact c8712

theorem publicBatchWrapper86_f1965 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 47) = a (.virt 11208) - a (.virt 17211) := by
  have c8713 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.1
  have c8714 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8715 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_11
  simp only [← c8713, ← c8714, k3, ← c8715] at e_126_11
  have hr := e_126_11
  linear_combination hr

theorem publicBatchWrapper86_f1966 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 79) = a (.wire 57 51) * a (.wire 126 47) := by
  have c8716 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8717 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8718 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_125_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row125 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_125_19
  simp only [← c8716, ← c8717, ← c8718] at e_125_19
  have hr := e_125_19
  linear_combination hr

theorem publicBatchWrapper86_f1967 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 125 79) = a (.virt 200) := by
  have c8719 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8719

theorem publicBatchWrapper86_f1968 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 51) = a (.virt 11209) - a (.virt 17212) := by
  have c8720 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8721 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8722 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_12
  simp only [← c8720, ← c8721, k3, ← c8722] at e_126_12
  have hr := e_126_12
  linear_combination hr

theorem publicBatchWrapper86_f1969 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 3) = a (.wire 57 51) * a (.wire 126 51) := by
  have c8723 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8724 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8725 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_0
  simp only [← c8723, ← c8724, ← c8725] at e_127_0
  have hr := e_127_0
  linear_combination hr

theorem publicBatchWrapper86_f1970 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 3) = a (.virt 200) := by
  have c8726 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8726

theorem publicBatchWrapper86_f1971 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 55) = a (.virt 11403) - a (.virt 17206) := by
  have c8727 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8728 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8729 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_13
  simp only [← c8727, ← c8728, k3, ← c8729] at e_126_13
  have hr := e_126_13
  linear_combination hr

theorem publicBatchWrapper86_f1972 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 7) = a (.wire 59 7) * a (.wire 126 55) := by
  have c8730 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8731 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8732 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_1
  simp only [← c8730, ← c8731, ← c8732] at e_127_1
  have hr := e_127_1
  linear_combination hr

theorem publicBatchWrapper86_f1973 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 7) = a (.virt 200) := by
  have c8733 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8733

theorem publicBatchWrapper86_f1974 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 59) = a (.virt 11404) - a (.virt 17207) := by
  have c8734 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8735 := (publicBatchWrapper86_copies272 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8736 := (publicBatchWrapper86_copies273 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_14
  simp only [← c8734, ← c8735, k3, ← c8736] at e_126_14
  have hr := e_126_14
  linear_combination hr

theorem publicBatchWrapper86_f1975 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 11) = a (.wire 59 7) * a (.wire 126 59) := by
  have c8737 := (publicBatchWrapper86_copies273 a h).2.1
  have c8738 := (publicBatchWrapper86_copies273 a h).2.2.1
  have c8739 := (publicBatchWrapper86_copies273 a h).2.2.2.1
  have e_127_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_2
  simp only [← c8737, ← c8738, ← c8739] at e_127_2
  have hr := e_127_2
  linear_combination hr

theorem publicBatchWrapper86_f1976 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 11) = a (.virt 200) := by
  have c8740 := (publicBatchWrapper86_copies273 a h).2.2.2.2.1
  exact c8740

theorem publicBatchWrapper86_f1977 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 63) = a (.virt 11405) - a (.virt 17208) := by
  have c8741 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.1
  have c8742 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.1
  have c8743 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_15
  simp only [← c8741, ← c8742, k3, ← c8743] at e_126_15
  have hr := e_126_15
  linear_combination hr

theorem publicBatchWrapper86_f1978 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 15) = a (.wire 59 7) * a (.wire 126 63) := by
  have c8744 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.1
  have c8745 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.1
  have c8746 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_127_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_3
  simp only [← c8744, ← c8745, ← c8746] at e_127_3
  have hr := e_127_3
  linear_combination hr

theorem publicBatchWrapper86_f1979 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 15) = a (.virt 200) := by
  have c8747 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c8747

theorem publicBatchWrapper86_f1980 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 67) = a (.virt 11406) - a (.virt 17209) := by
  have c8748 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8749 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8750 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_16
  simp only [← c8748, ← c8749, k3, ← c8750] at e_126_16
  have hr := e_126_16
  linear_combination hr

theorem publicBatchWrapper86_f1981 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 19) = a (.wire 59 7) * a (.wire 126 67) := by
  have c8751 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8752 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8753 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_4
  simp only [← c8751, ← c8752, ← c8753] at e_127_4
  have hr := e_127_4
  linear_combination hr

theorem publicBatchWrapper86_f1982 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 19) = a (.virt 200) := by
  have c8754 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8754

theorem publicBatchWrapper86_f1983 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 71) = a (.virt 11407) - a (.virt 17210) := by
  have c8755 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8756 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8757 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_17
  simp only [← c8755, ← c8756, k3, ← c8757] at e_126_17
  have hr := e_126_17
  linear_combination hr

theorem publicBatchWrapper86_f1984 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 23) = a (.wire 59 7) * a (.wire 126 71) := by
  have c8758 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8759 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8760 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_5
  simp only [← c8758, ← c8759, ← c8760] at e_127_5
  have hr := e_127_5
  linear_combination hr

theorem publicBatchWrapper86_f1985 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 23) = a (.virt 200) := by
  have c8761 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8761

theorem publicBatchWrapper86_f1986 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 75) = a (.virt 11408) - a (.virt 17211) := by
  have c8762 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8763 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8764 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_18
  simp only [← c8762, ← c8763, k3, ← c8764] at e_126_18
  have hr := e_126_18
  linear_combination hr

theorem publicBatchWrapper86_f1987 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 27) = a (.wire 59 7) * a (.wire 126 75) := by
  have c8765 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8766 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8767 := (publicBatchWrapper86_copies273 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_127_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_6
  simp only [← c8765, ← c8766, ← c8767] at e_127_6
  have hr := e_127_6
  linear_combination hr

theorem publicBatchWrapper86_f1988 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 27) = a (.virt 200) := by
  have c8768 := (publicBatchWrapper86_copies274 a h).1
  exact c8768

theorem publicBatchWrapper86_f1989 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 126 79) = a (.virt 11409) - a (.virt 17212) := by
  have c8769 := (publicBatchWrapper86_copies274 a h).2.1
  have c8770 := (publicBatchWrapper86_copies274 a h).2.2.1
  have c8771 := (publicBatchWrapper86_copies274 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_126_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row126 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_126_19
  simp only [← c8769, ← c8770, k3, ← c8771] at e_126_19
  have hr := e_126_19
  linear_combination hr

theorem publicBatchWrapper86_f1990 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 31) = a (.wire 59 7) * a (.wire 126 79) := by
  have c8772 := (publicBatchWrapper86_copies274 a h).2.2.2.2.1
  have c8773 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.1
  have c8774 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.1
  have e_127_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_7
  simp only [← c8772, ← c8773, ← c8774] at e_127_7
  have hr := e_127_7
  linear_combination hr

theorem publicBatchWrapper86_f1991 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 31) = a (.virt 200) := by
  have c8775 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.1
  exact c8775

theorem publicBatchWrapper86_f1992 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 3) = a (.virt 11603) - a (.virt 17206) := by
  have c8776 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.1
  have c8777 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.1
  have c8778 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_0
  simp only [← c8776, ← c8777, k3, ← c8778] at e_128_0
  have hr := e_128_0
  linear_combination hr

theorem publicBatchWrapper86_f1993 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 35) = a (.wire 59 43) * a (.wire 128 3) := by
  have c8779 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8780 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8781 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_8
  simp only [← c8779, ← c8780, ← c8781] at e_127_8
  have hr := e_127_8
  linear_combination hr

theorem publicBatchWrapper86_f1994 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 35) = a (.virt 200) := by
  have c8782 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8782

theorem publicBatchWrapper86_f1995 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 7) = a (.virt 11604) - a (.virt 17207) := by
  have c8783 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8784 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8785 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_1
  simp only [← c8783, ← c8784, k3, ← c8785] at e_128_1
  have hr := e_128_1
  linear_combination hr

theorem publicBatchWrapper86_f1996 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 39) = a (.wire 59 43) * a (.wire 128 7) := by
  have c8786 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8787 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8788 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_9
  simp only [← c8786, ← c8787, ← c8788] at e_127_9
  have hr := e_127_9
  linear_combination hr

theorem publicBatchWrapper86_f1997 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 39) = a (.virt 200) := by
  have c8789 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8789

theorem publicBatchWrapper86_f1998 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 11) = a (.virt 11605) - a (.virt 17208) := by
  have c8790 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8791 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8792 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_2
  simp only [← c8790, ← c8791, k3, ← c8792] at e_128_2
  have hr := e_128_2
  linear_combination hr

theorem publicBatchWrapper86_f1999 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 43) = a (.wire 59 43) * a (.wire 128 11) := by
  have c8793 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8794 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8795 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_10
  simp only [← c8793, ← c8794, ← c8795] at e_127_10
  have hr := e_127_10
  linear_combination hr

theorem publicBatchWrapper86_f2000 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 43) = a (.virt 200) := by
  have c8796 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8796

theorem publicBatchWrapper86_f2001 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 15) = a (.virt 11606) - a (.virt 17209) := by
  have c8797 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8798 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8799 := (publicBatchWrapper86_copies274 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_3
  simp only [← c8797, ← c8798, k3, ← c8799] at e_128_3
  have hr := e_128_3
  linear_combination hr

theorem publicBatchWrapper86_f2002 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 47) = a (.wire 59 43) * a (.wire 128 15) := by
  have c8800 := (publicBatchWrapper86_copies275 a h).1
  have c8801 := (publicBatchWrapper86_copies275 a h).2.1
  have c8802 := (publicBatchWrapper86_copies275 a h).2.2.1
  have e_127_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_11
  simp only [← c8800, ← c8801, ← c8802] at e_127_11
  have hr := e_127_11
  linear_combination hr

theorem publicBatchWrapper86_f2003 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 47) = a (.virt 200) := by
  have c8803 := (publicBatchWrapper86_copies275 a h).2.2.2.1
  exact c8803

theorem publicBatchWrapper86_f2004 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 19) = a (.virt 11607) - a (.virt 17210) := by
  have c8804 := (publicBatchWrapper86_copies275 a h).2.2.2.2.1
  have c8805 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.1
  have c8806 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_4
  simp only [← c8804, ← c8805, k3, ← c8806] at e_128_4
  have hr := e_128_4
  linear_combination hr

theorem publicBatchWrapper86_f2005 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 51) = a (.wire 59 43) * a (.wire 128 19) := by
  have c8807 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.1
  have c8808 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.1
  have c8809 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.1
  have e_127_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_12
  simp only [← c8807, ← c8808, ← c8809] at e_127_12
  have hr := e_127_12
  linear_combination hr

theorem publicBatchWrapper86_f2006 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 51) = a (.virt 200) := by
  have c8810 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c8810

theorem publicBatchWrapper86_f2007 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 23) = a (.virt 11608) - a (.virt 17211) := by
  have c8811 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8812 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8813 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_5
  simp only [← c8811, ← c8812, k3, ← c8813] at e_128_5
  have hr := e_128_5
  linear_combination hr

theorem publicBatchWrapper86_f2008 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 55) = a (.wire 59 43) * a (.wire 128 23) := by
  have c8814 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8815 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8816 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_13
  simp only [← c8814, ← c8815, ← c8816] at e_127_13
  have hr := e_127_13
  linear_combination hr

theorem publicBatchWrapper86_f2009 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 55) = a (.virt 200) := by
  have c8817 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8817

theorem publicBatchWrapper86_f2010 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 27) = a (.virt 11609) - a (.virt 17212) := by
  have c8818 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8819 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8820 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_6
  simp only [← c8818, ← c8819, k3, ← c8820] at e_128_6
  have hr := e_128_6
  linear_combination hr

theorem publicBatchWrapper86_f2011 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 59) = a (.wire 59 43) * a (.wire 128 27) := by
  have c8821 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8822 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8823 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_14
  simp only [← c8821, ← c8822, ← c8823] at e_127_14
  have hr := e_127_14
  linear_combination hr

theorem publicBatchWrapper86_f2012 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 59) = a (.virt 200) := by
  have c8824 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8824

theorem publicBatchWrapper86_f2013 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 31) = a (.virt 11803) - a (.virt 17206) := by
  have c8825 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8826 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8827 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_7
  simp only [← c8825, ← c8826, k3, ← c8827] at e_128_7
  have hr := e_128_7
  linear_combination hr

theorem publicBatchWrapper86_f2014 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 63) = a (.wire 59 79) * a (.wire 128 31) := by
  have c8828 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8829 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8830 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_15
  simp only [← c8828, ← c8829, ← c8830] at e_127_15
  have hr := e_127_15
  linear_combination hr

theorem publicBatchWrapper86_f2015 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 63) = a (.virt 200) := by
  have c8831 := (publicBatchWrapper86_copies275 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c8831

theorem publicBatchWrapper86_f2016 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 35) = a (.virt 11804) - a (.virt 17207) := by
  have c8832 := (publicBatchWrapper86_copies276 a h).1
  have c8833 := (publicBatchWrapper86_copies276 a h).2.1
  have c8834 := (publicBatchWrapper86_copies276 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_8
  simp only [← c8832, ← c8833, k3, ← c8834] at e_128_8
  have hr := e_128_8
  linear_combination hr

theorem publicBatchWrapper86_f2017 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 67) = a (.wire 59 79) * a (.wire 128 35) := by
  have c8835 := (publicBatchWrapper86_copies276 a h).2.2.2.1
  have c8836 := (publicBatchWrapper86_copies276 a h).2.2.2.2.1
  have c8837 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.1
  have e_127_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_16
  simp only [← c8835, ← c8836, ← c8837] at e_127_16
  have hr := e_127_16
  linear_combination hr

theorem publicBatchWrapper86_f2018 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 67) = a (.virt 200) := by
  have c8838 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.1
  exact c8838

theorem publicBatchWrapper86_f2019 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 39) = a (.virt 11805) - a (.virt 17208) := by
  have c8839 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.1
  have c8840 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.1
  have c8841 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_9
  simp only [← c8839, ← c8840, k3, ← c8841] at e_128_9
  have hr := e_128_9
  linear_combination hr

theorem publicBatchWrapper86_f2020 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 71) = a (.wire 59 79) * a (.wire 128 39) := by
  have c8842 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8843 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8844 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_17
  simp only [← c8842, ← c8843, ← c8844] at e_127_17
  have hr := e_127_17
  linear_combination hr

theorem publicBatchWrapper86_f2021 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 71) = a (.virt 200) := by
  have c8845 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8845

theorem publicBatchWrapper86_f2022 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 43) = a (.virt 11806) - a (.virt 17209) := by
  have c8846 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8847 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8848 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_10
  simp only [← c8846, ← c8847, k3, ← c8848] at e_128_10
  have hr := e_128_10
  linear_combination hr

theorem publicBatchWrapper86_f2023 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 75) = a (.wire 59 79) * a (.wire 128 43) := by
  have c8849 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8850 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8851 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_18
  simp only [← c8849, ← c8850, ← c8851] at e_127_18
  have hr := e_127_18
  linear_combination hr

theorem publicBatchWrapper86_f2024 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 75) = a (.virt 200) := by
  have c8852 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8852

theorem publicBatchWrapper86_f2025 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 47) = a (.virt 11807) - a (.virt 17210) := by
  have c8853 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8854 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8855 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_11
  simp only [← c8853, ← c8854, k3, ← c8855] at e_128_11
  have hr := e_128_11
  linear_combination hr

theorem publicBatchWrapper86_f2026 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 79) = a (.wire 59 79) * a (.wire 128 47) := by
  have c8856 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8857 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8858 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_127_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row127 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_127_19
  simp only [← c8856, ← c8857, ← c8858] at e_127_19
  have hr := e_127_19
  linear_combination hr

theorem publicBatchWrapper86_f2027 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 127 79) = a (.virt 200) := by
  have c8859 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8859

theorem publicBatchWrapper86_f2028 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 51) = a (.virt 11808) - a (.virt 17211) := by
  have c8860 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8861 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8862 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_12
  simp only [← c8860, ← c8861, k3, ← c8862] at e_128_12
  have hr := e_128_12
  linear_combination hr

theorem publicBatchWrapper86_f2029 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 3) = a (.wire 59 79) * a (.wire 128 51) := by
  have c8863 := (publicBatchWrapper86_copies276 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8864 := (publicBatchWrapper86_copies277 a h).1
  have c8865 := (publicBatchWrapper86_copies277 a h).2.1
  have e_129_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_0
  simp only [← c8863, ← c8864, ← c8865] at e_129_0
  have hr := e_129_0
  linear_combination hr

theorem publicBatchWrapper86_f2030 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 3) = a (.virt 200) := by
  have c8866 := (publicBatchWrapper86_copies277 a h).2.2.1
  exact c8866

theorem publicBatchWrapper86_f2031 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 55) = a (.virt 11809) - a (.virt 17212) := by
  have c8867 := (publicBatchWrapper86_copies277 a h).2.2.2.1
  have c8868 := (publicBatchWrapper86_copies277 a h).2.2.2.2.1
  have c8869 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_13
  simp only [← c8867, ← c8868, k3, ← c8869] at e_128_13
  have hr := e_128_13
  linear_combination hr

theorem publicBatchWrapper86_f2032 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 7) = a (.wire 59 79) * a (.wire 128 55) := by
  have c8870 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.1
  have c8871 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.1
  have c8872 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.1
  have e_129_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_1
  simp only [← c8870, ← c8871, ← c8872] at e_129_1
  have hr := e_129_1
  linear_combination hr

theorem publicBatchWrapper86_f2033 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 7) = a (.virt 200) := by
  have c8873 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.1
  exact c8873

theorem publicBatchWrapper86_f2034 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 59) = a (.virt 12003) - a (.virt 17206) := by
  have c8874 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8875 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c8876 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_14
  simp only [← c8874, ← c8875, k3, ← c8876] at e_128_14
  have hr := e_128_14
  linear_combination hr

theorem publicBatchWrapper86_f2035 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 11) = a (.wire 61 35) * a (.wire 128 59) := by
  have c8877 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8878 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8879 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_2
  simp only [← c8877, ← c8878, ← c8879] at e_129_2
  have hr := e_129_2
  linear_combination hr

theorem publicBatchWrapper86_f2036 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 11) = a (.virt 200) := by
  have c8880 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8880

theorem publicBatchWrapper86_f2037 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 63) = a (.virt 12004) - a (.virt 17207) := by
  have c8881 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8882 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8883 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_15
  simp only [← c8881, ← c8882, k3, ← c8883] at e_128_15
  have hr := e_128_15
  linear_combination hr

theorem publicBatchWrapper86_f2038 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 15) = a (.wire 61 35) * a (.wire 128 63) := by
  have c8884 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8885 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8886 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_3
  simp only [← c8884, ← c8885, ← c8886] at e_129_3
  have hr := e_129_3
  linear_combination hr

theorem publicBatchWrapper86_f2039 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 15) = a (.virt 200) := by
  have c8887 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8887

theorem publicBatchWrapper86_f2040 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 67) = a (.virt 12005) - a (.virt 17208) := by
  have c8888 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8889 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8890 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_16
  simp only [← c8888, ← c8889, k3, ← c8890] at e_128_16
  have hr := e_128_16
  linear_combination hr

theorem publicBatchWrapper86_f2041 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 19) = a (.wire 61 35) * a (.wire 128 67) := by
  have c8891 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8892 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8893 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_4
  simp only [← c8891, ← c8892, ← c8893] at e_129_4
  have hr := e_129_4
  linear_combination hr

theorem publicBatchWrapper86_f2042 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 19) = a (.virt 200) := by
  have c8894 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8894

theorem publicBatchWrapper86_f2043 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 71) = a (.virt 12006) - a (.virt 17209) := by
  have c8895 := (publicBatchWrapper86_copies277 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8896 := (publicBatchWrapper86_copies278 a h).1
  have c8897 := (publicBatchWrapper86_copies278 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_17
  simp only [← c8895, ← c8896, k3, ← c8897] at e_128_17
  have hr := e_128_17
  linear_combination hr

theorem publicBatchWrapper86_f2044 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 23) = a (.wire 61 35) * a (.wire 128 71) := by
  have c8898 := (publicBatchWrapper86_copies278 a h).2.2.1
  have c8899 := (publicBatchWrapper86_copies278 a h).2.2.2.1
  have c8900 := (publicBatchWrapper86_copies278 a h).2.2.2.2.1
  have e_129_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_5
  simp only [← c8898, ← c8899, ← c8900] at e_129_5
  have hr := e_129_5
  linear_combination hr

theorem publicBatchWrapper86_f2045 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 23) = a (.virt 200) := by
  have c8901 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.1
  exact c8901

theorem publicBatchWrapper86_f2046 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 75) = a (.virt 12007) - a (.virt 17210) := by
  have c8902 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.1
  have c8903 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.1
  have c8904 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_18
  simp only [← c8902, ← c8903, k3, ← c8904] at e_128_18
  have hr := e_128_18
  linear_combination hr

theorem publicBatchWrapper86_f2047 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 27) = a (.wire 61 35) * a (.wire 128 75) := by
  have c8905 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.1
  have c8906 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8907 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_6
  simp only [← c8905, ← c8906, ← c8907] at e_129_6
  have hr := e_129_6
  linear_combination hr

theorem publicBatchWrapper86_f2048 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 27) = a (.virt 200) := by
  have c8908 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8908

theorem publicBatchWrapper86_f2049 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 128 79) = a (.virt 12008) - a (.virt 17211) := by
  have c8909 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8910 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8911 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_128_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row128 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_128_19
  simp only [← c8909, ← c8910, k3, ← c8911] at e_128_19
  have hr := e_128_19
  linear_combination hr

theorem publicBatchWrapper86_f2050 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 31) = a (.wire 61 35) * a (.wire 128 79) := by
  have c8912 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8913 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8914 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_7
  simp only [← c8912, ← c8913, ← c8914] at e_129_7
  have hr := e_129_7
  linear_combination hr

theorem publicBatchWrapper86_f2051 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 31) = a (.virt 200) := by
  have c8915 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8915

theorem publicBatchWrapper86_f2052 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 3) = a (.virt 12009) - a (.virt 17212) := by
  have c8916 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8917 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8918 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_0
  simp only [← c8916, ← c8917, k3, ← c8918] at e_130_0
  have hr := e_130_0
  linear_combination hr

theorem publicBatchWrapper86_f2053 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 35) = a (.wire 61 35) * a (.wire 130 3) := by
  have c8919 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8920 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8921 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_8
  simp only [← c8919, ← c8920, ← c8921] at e_129_8
  have hr := e_129_8
  linear_combination hr

theorem publicBatchWrapper86_f2054 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 35) = a (.virt 200) := by
  have c8922 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8922

theorem publicBatchWrapper86_f2055 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 7) = a (.virt 12203) - a (.virt 17206) := by
  have c8923 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8924 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8925 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_1
  simp only [← c8923, ← c8924, k3, ← c8925] at e_130_1
  have hr := e_130_1
  linear_combination hr

theorem publicBatchWrapper86_f2056 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 39) = a (.wire 61 71) * a (.wire 130 7) := by
  have c8926 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8927 := (publicBatchWrapper86_copies278 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8928 := (publicBatchWrapper86_copies279 a h).1
  have e_129_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_9
  simp only [← c8926, ← c8927, ← c8928] at e_129_9
  have hr := e_129_9
  linear_combination hr

theorem publicBatchWrapper86_f2057 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 39) = a (.virt 200) := by
  have c8929 := (publicBatchWrapper86_copies279 a h).2.1
  exact c8929

theorem publicBatchWrapper86_f2058 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 11) = a (.virt 12204) - a (.virt 17207) := by
  have c8930 := (publicBatchWrapper86_copies279 a h).2.2.1
  have c8931 := (publicBatchWrapper86_copies279 a h).2.2.2.1
  have c8932 := (publicBatchWrapper86_copies279 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_2
  simp only [← c8930, ← c8931, k3, ← c8932] at e_130_2
  have hr := e_130_2
  linear_combination hr

theorem publicBatchWrapper86_f2059 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 43) = a (.wire 61 71) * a (.wire 130 11) := by
  have c8933 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.1
  have c8934 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.1
  have c8935 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.1
  have e_129_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_10
  simp only [← c8933, ← c8934, ← c8935] at e_129_10
  have hr := e_129_10
  linear_combination hr

theorem publicBatchWrapper86_f2060 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 43) = a (.virt 200) := by
  have c8936 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.1
  exact c8936

theorem publicBatchWrapper86_f2061 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 15) = a (.virt 12205) - a (.virt 17208) := by
  have c8937 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.1
  have c8938 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.1
  have c8939 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_3
  simp only [← c8937, ← c8938, k3, ← c8939] at e_130_3
  have hr := e_130_3
  linear_combination hr

theorem publicBatchWrapper86_f2062 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 47) = a (.wire 61 71) * a (.wire 130 15) := by
  have c8940 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8941 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8942 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_11
  simp only [← c8940, ← c8941, ← c8942] at e_129_11
  have hr := e_129_11
  linear_combination hr

theorem publicBatchWrapper86_f2063 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 47) = a (.virt 200) := by
  have c8943 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8943

theorem publicBatchWrapper86_f2064 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 19) = a (.virt 12206) - a (.virt 17209) := by
  have c8944 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8945 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8946 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_4
  simp only [← c8944, ← c8945, k3, ← c8946] at e_130_4
  have hr := e_130_4
  linear_combination hr

theorem publicBatchWrapper86_f2065 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 51) = a (.wire 61 71) * a (.wire 130 19) := by
  have c8947 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8948 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8949 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_12
  simp only [← c8947, ← c8948, ← c8949] at e_129_12
  have hr := e_129_12
  linear_combination hr

theorem publicBatchWrapper86_f2066 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 51) = a (.virt 200) := by
  have c8950 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8950

theorem publicBatchWrapper86_f2067 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 23) = a (.virt 12207) - a (.virt 17210) := by
  have c8951 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8952 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8953 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_5
  simp only [← c8951, ← c8952, k3, ← c8953] at e_130_5
  have hr := e_130_5
  linear_combination hr

theorem publicBatchWrapper86_f2068 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 55) = a (.wire 61 71) * a (.wire 130 23) := by
  have c8954 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8955 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8956 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_13
  simp only [← c8954, ← c8955, ← c8956] at e_129_13
  have hr := e_129_13
  linear_combination hr

theorem publicBatchWrapper86_f2069 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 55) = a (.virt 200) := by
  have c8957 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8957

theorem publicBatchWrapper86_f2070 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 27) = a (.virt 12208) - a (.virt 17211) := by
  have c8958 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8959 := (publicBatchWrapper86_copies279 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c8960 := (publicBatchWrapper86_copies280 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_6
  simp only [← c8958, ← c8959, k3, ← c8960] at e_130_6
  have hr := e_130_6
  linear_combination hr

theorem publicBatchWrapper86_f2071 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 59) = a (.wire 61 71) * a (.wire 130 27) := by
  have c8961 := (publicBatchWrapper86_copies280 a h).2.1
  have c8962 := (publicBatchWrapper86_copies280 a h).2.2.1
  have c8963 := (publicBatchWrapper86_copies280 a h).2.2.2.1
  have e_129_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_14
  simp only [← c8961, ← c8962, ← c8963] at e_129_14
  have hr := e_129_14
  linear_combination hr

theorem publicBatchWrapper86_f2072 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 59) = a (.virt 200) := by
  have c8964 := (publicBatchWrapper86_copies280 a h).2.2.2.2.1
  exact c8964

theorem publicBatchWrapper86_f2073 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 31) = a (.virt 12209) - a (.virt 17212) := by
  have c8965 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.1
  have c8966 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.1
  have c8967 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_7
  simp only [← c8965, ← c8966, k3, ← c8967] at e_130_7
  have hr := e_130_7
  linear_combination hr

theorem publicBatchWrapper86_f2074 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 63) = a (.wire 61 71) * a (.wire 130 31) := by
  have c8968 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.1
  have c8969 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.1
  have c8970 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_129_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_15
  simp only [← c8968, ← c8969, ← c8970] at e_129_15
  have hr := e_129_15
  linear_combination hr

theorem publicBatchWrapper86_f2075 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 63) = a (.virt 200) := by
  have c8971 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c8971

theorem publicBatchWrapper86_f2076 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 35) = a (.virt 12403) - a (.virt 17206) := by
  have c8972 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8973 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8974 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_8
  simp only [← c8972, ← c8973, k3, ← c8974] at e_130_8
  have hr := e_130_8
  linear_combination hr

theorem publicBatchWrapper86_f2077 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 67) = a (.wire 63 27) * a (.wire 130 35) := by
  have c8975 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8976 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8977 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_16
  simp only [← c8975, ← c8976, ← c8977] at e_129_16
  have hr := e_129_16
  linear_combination hr

theorem publicBatchWrapper86_f2078 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 67) = a (.virt 200) := by
  have c8978 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8978

theorem publicBatchWrapper86_f2079 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 39) = a (.virt 12404) - a (.virt 17207) := by
  have c8979 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8980 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8981 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_9
  simp only [← c8979, ← c8980, k3, ← c8981] at e_130_9
  have hr := e_130_9
  linear_combination hr

theorem publicBatchWrapper86_f2080 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 71) = a (.wire 63 27) * a (.wire 130 39) := by
  have c8982 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8983 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8984 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_129_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_17
  simp only [← c8982, ← c8983, ← c8984] at e_129_17
  have hr := e_129_17
  linear_combination hr

theorem publicBatchWrapper86_f2081 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 71) = a (.virt 200) := by
  have c8985 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c8985

theorem publicBatchWrapper86_f2082 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 43) = a (.virt 12405) - a (.virt 17208) := by
  have c8986 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8987 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8988 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_10
  simp only [← c8986, ← c8987, k3, ← c8988] at e_130_10
  have hr := e_130_10
  linear_combination hr

theorem publicBatchWrapper86_f2083 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 75) = a (.wire 63 27) * a (.wire 130 43) := by
  have c8989 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8990 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c8991 := (publicBatchWrapper86_copies280 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_129_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_18
  simp only [← c8989, ← c8990, ← c8991] at e_129_18
  have hr := e_129_18
  linear_combination hr

theorem publicBatchWrapper86_f2084 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 75) = a (.virt 200) := by
  have c8992 := (publicBatchWrapper86_copies281 a h).1
  exact c8992

theorem publicBatchWrapper86_f2085 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 47) = a (.virt 12406) - a (.virt 17209) := by
  have c8993 := (publicBatchWrapper86_copies281 a h).2.1
  have c8994 := (publicBatchWrapper86_copies281 a h).2.2.1
  have c8995 := (publicBatchWrapper86_copies281 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_11
  simp only [← c8993, ← c8994, k3, ← c8995] at e_130_11
  have hr := e_130_11
  linear_combination hr

theorem publicBatchWrapper86_f2086 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 79) = a (.wire 63 27) * a (.wire 130 47) := by
  have c8996 := (publicBatchWrapper86_copies281 a h).2.2.2.2.1
  have c8997 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.1
  have c8998 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.1
  have e_129_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row129 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_129_19
  simp only [← c8996, ← c8997, ← c8998] at e_129_19
  have hr := e_129_19
  linear_combination hr

theorem publicBatchWrapper86_f2087 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 129 79) = a (.virt 200) := by
  have c8999 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.1
  exact c8999

theorem publicBatchWrapper86_f2088 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 51) = a (.virt 12407) - a (.virt 17210) := by
  have c9000 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.1
  have c9001 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.1
  have c9002 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_12
  simp only [← c9000, ← c9001, k3, ← c9002] at e_130_12
  have hr := e_130_12
  linear_combination hr

theorem publicBatchWrapper86_f2089 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 3) = a (.wire 63 27) * a (.wire 130 51) := by
  have c9003 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9004 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9005 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_0
  simp only [← c9003, ← c9004, ← c9005] at e_131_0
  have hr := e_131_0
  linear_combination hr

theorem publicBatchWrapper86_f2090 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 3) = a (.virt 200) := by
  have c9006 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9006

theorem publicBatchWrapper86_f2091 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 55) = a (.virt 12408) - a (.virt 17211) := by
  have c9007 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9008 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9009 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_13
  simp only [← c9007, ← c9008, k3, ← c9009] at e_130_13
  have hr := e_130_13
  linear_combination hr

theorem publicBatchWrapper86_f2092 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 7) = a (.wire 63 27) * a (.wire 130 55) := by
  have c9010 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9011 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9012 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_1
  simp only [← c9010, ← c9011, ← c9012] at e_131_1
  have hr := e_131_1
  linear_combination hr

theorem publicBatchWrapper86_f2093 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 7) = a (.virt 200) := by
  have c9013 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9013

theorem publicBatchWrapper86_f2094 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 59) = a (.virt 12409) - a (.virt 17212) := by
  have c9014 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9015 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9016 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_14
  simp only [← c9014, ← c9015, k3, ← c9016] at e_130_14
  have hr := e_130_14
  linear_combination hr

theorem publicBatchWrapper86_f2095 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 11) = a (.wire 63 27) * a (.wire 130 59) := by
  have c9017 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9018 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9019 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_2
  simp only [← c9017, ← c9018, ← c9019] at e_131_2
  have hr := e_131_2
  linear_combination hr

theorem publicBatchWrapper86_f2096 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 11) = a (.virt 200) := by
  have c9020 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9020

theorem publicBatchWrapper86_f2097 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 63) = a (.virt 12603) - a (.virt 17206) := by
  have c9021 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9022 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9023 := (publicBatchWrapper86_copies281 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_15
  simp only [← c9021, ← c9022, k3, ← c9023] at e_130_15
  have hr := e_130_15
  linear_combination hr

theorem publicBatchWrapper86_f2098 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 15) = a (.wire 63 63) * a (.wire 130 63) := by
  have c9024 := (publicBatchWrapper86_copies282 a h).1
  have c9025 := (publicBatchWrapper86_copies282 a h).2.1
  have c9026 := (publicBatchWrapper86_copies282 a h).2.2.1
  have e_131_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_3
  simp only [← c9024, ← c9025, ← c9026] at e_131_3
  have hr := e_131_3
  linear_combination hr

theorem publicBatchWrapper86_f2099 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 15) = a (.virt 200) := by
  have c9027 := (publicBatchWrapper86_copies282 a h).2.2.2.1
  exact c9027

theorem publicBatchWrapper86_f2100 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 67) = a (.virt 12604) - a (.virt 17207) := by
  have c9028 := (publicBatchWrapper86_copies282 a h).2.2.2.2.1
  have c9029 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.1
  have c9030 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_16
  simp only [← c9028, ← c9029, k3, ← c9030] at e_130_16
  have hr := e_130_16
  linear_combination hr

theorem publicBatchWrapper86_f2101 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 19) = a (.wire 63 63) * a (.wire 130 67) := by
  have c9031 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.1
  have c9032 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.1
  have c9033 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.1
  have e_131_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_4
  simp only [← c9031, ← c9032, ← c9033] at e_131_4
  have hr := e_131_4
  linear_combination hr

theorem publicBatchWrapper86_f2102 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 19) = a (.virt 200) := by
  have c9034 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c9034

theorem publicBatchWrapper86_f2103 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 71) = a (.virt 12605) - a (.virt 17208) := by
  have c9035 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9036 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9037 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_17
  simp only [← c9035, ← c9036, k3, ← c9037] at e_130_17
  have hr := e_130_17
  linear_combination hr

theorem publicBatchWrapper86_f2104 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 23) = a (.wire 63 63) * a (.wire 130 71) := by
  have c9038 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9039 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9040 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_5
  simp only [← c9038, ← c9039, ← c9040] at e_131_5
  have hr := e_131_5
  linear_combination hr

theorem publicBatchWrapper86_f2105 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 23) = a (.virt 200) := by
  have c9041 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9041

theorem publicBatchWrapper86_f2106 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 75) = a (.virt 12606) - a (.virt 17209) := by
  have c9042 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9043 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9044 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_18
  simp only [← c9042, ← c9043, k3, ← c9044] at e_130_18
  have hr := e_130_18
  linear_combination hr

theorem publicBatchWrapper86_f2107 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 27) = a (.wire 63 63) * a (.wire 130 75) := by
  have c9045 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9046 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9047 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_6
  simp only [← c9045, ← c9046, ← c9047] at e_131_6
  have hr := e_131_6
  linear_combination hr

theorem publicBatchWrapper86_f2108 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 27) = a (.virt 200) := by
  have c9048 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9048

theorem publicBatchWrapper86_f2109 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 130 79) = a (.virt 12607) - a (.virt 17210) := by
  have c9049 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9050 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9051 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_130_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row130 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_130_19
  simp only [← c9049, ← c9050, k3, ← c9051] at e_130_19
  have hr := e_130_19
  linear_combination hr

theorem publicBatchWrapper86_f2110 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 31) = a (.wire 63 63) * a (.wire 130 79) := by
  have c9052 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9053 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9054 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_7
  simp only [← c9052, ← c9053, ← c9054] at e_131_7
  have hr := e_131_7
  linear_combination hr

theorem publicBatchWrapper86_f2111 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 31) = a (.virt 200) := by
  have c9055 := (publicBatchWrapper86_copies282 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c9055

theorem publicBatchWrapper86_f2112 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 3) = a (.virt 12608) - a (.virt 17211) := by
  have c9056 := (publicBatchWrapper86_copies283 a h).1
  have c9057 := (publicBatchWrapper86_copies283 a h).2.1
  have c9058 := (publicBatchWrapper86_copies283 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_0
  simp only [← c9056, ← c9057, k3, ← c9058] at e_132_0
  have hr := e_132_0
  linear_combination hr

theorem publicBatchWrapper86_f2113 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 35) = a (.wire 63 63) * a (.wire 132 3) := by
  have c9059 := (publicBatchWrapper86_copies283 a h).2.2.2.1
  have c9060 := (publicBatchWrapper86_copies283 a h).2.2.2.2.1
  have c9061 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.1
  have e_131_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_8
  simp only [← c9059, ← c9060, ← c9061] at e_131_8
  have hr := e_131_8
  linear_combination hr

theorem publicBatchWrapper86_f2114 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 35) = a (.virt 200) := by
  have c9062 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.1
  exact c9062

theorem publicBatchWrapper86_f2115 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 7) = a (.virt 12609) - a (.virt 17212) := by
  have c9063 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.1
  have c9064 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.1
  have c9065 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_1
  simp only [← c9063, ← c9064, k3, ← c9065] at e_132_1
  have hr := e_132_1
  linear_combination hr

theorem publicBatchWrapper86_f2116 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 39) = a (.wire 63 63) * a (.wire 132 7) := by
  have c9066 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9067 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9068 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_9
  simp only [← c9066, ← c9067, ← c9068] at e_131_9
  have hr := e_131_9
  linear_combination hr

theorem publicBatchWrapper86_f2117 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 39) = a (.virt 200) := by
  have c9069 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9069

theorem publicBatchWrapper86_f2118 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 11) = a (.virt 12803) - a (.virt 17206) := by
  have c9070 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9071 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9072 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_2
  simp only [← c9070, ← c9071, k3, ← c9072] at e_132_2
  have hr := e_132_2
  linear_combination hr

theorem publicBatchWrapper86_f2119 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 43) = a (.wire 66 19) * a (.wire 132 11) := by
  have c9073 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9074 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9075 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_10
  simp only [← c9073, ← c9074, ← c9075] at e_131_10
  have hr := e_131_10
  linear_combination hr

theorem publicBatchWrapper86_f2120 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 43) = a (.virt 200) := by
  have c9076 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9076

theorem publicBatchWrapper86_f2121 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 15) = a (.virt 12804) - a (.virt 17207) := by
  have c9077 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9078 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9079 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_3
  simp only [← c9077, ← c9078, k3, ← c9079] at e_132_3
  have hr := e_132_3
  linear_combination hr

theorem publicBatchWrapper86_f2122 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 47) = a (.wire 66 19) * a (.wire 132 15) := by
  have c9080 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9081 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9082 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_11
  simp only [← c9080, ← c9081, ← c9082] at e_131_11
  have hr := e_131_11
  linear_combination hr

theorem publicBatchWrapper86_f2123 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 47) = a (.virt 200) := by
  have c9083 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9083

theorem publicBatchWrapper86_f2124 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 19) = a (.virt 12805) - a (.virt 17208) := by
  have c9084 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9085 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9086 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_4
  simp only [← c9084, ← c9085, k3, ← c9086] at e_132_4
  have hr := e_132_4
  linear_combination hr

theorem publicBatchWrapper86_f2125 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 51) = a (.wire 66 19) * a (.wire 132 19) := by
  have c9087 := (publicBatchWrapper86_copies283 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9088 := (publicBatchWrapper86_copies284 a h).1
  have c9089 := (publicBatchWrapper86_copies284 a h).2.1
  have e_131_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_12
  simp only [← c9087, ← c9088, ← c9089] at e_131_12
  have hr := e_131_12
  linear_combination hr

theorem publicBatchWrapper86_f2126 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 51) = a (.virt 200) := by
  have c9090 := (publicBatchWrapper86_copies284 a h).2.2.1
  exact c9090

theorem publicBatchWrapper86_f2127 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 23) = a (.virt 12806) - a (.virt 17209) := by
  have c9091 := (publicBatchWrapper86_copies284 a h).2.2.2.1
  have c9092 := (publicBatchWrapper86_copies284 a h).2.2.2.2.1
  have c9093 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_5
  simp only [← c9091, ← c9092, k3, ← c9093] at e_132_5
  have hr := e_132_5
  linear_combination hr

theorem publicBatchWrapper86_f2128 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 55) = a (.wire 66 19) * a (.wire 132 23) := by
  have c9094 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.1
  have c9095 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.1
  have c9096 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.1
  have e_131_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_13
  simp only [← c9094, ← c9095, ← c9096] at e_131_13
  have hr := e_131_13
  linear_combination hr

theorem publicBatchWrapper86_f2129 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 55) = a (.virt 200) := by
  have c9097 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.1
  exact c9097

theorem publicBatchWrapper86_f2130 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 27) = a (.virt 12807) - a (.virt 17210) := by
  have c9098 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9099 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9100 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_6
  simp only [← c9098, ← c9099, k3, ← c9100] at e_132_6
  have hr := e_132_6
  linear_combination hr

theorem publicBatchWrapper86_f2131 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 59) = a (.wire 66 19) * a (.wire 132 27) := by
  have c9101 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9102 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9103 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_14
  simp only [← c9101, ← c9102, ← c9103] at e_131_14
  have hr := e_131_14
  linear_combination hr

theorem publicBatchWrapper86_f2132 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 59) = a (.virt 200) := by
  have c9104 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9104

theorem publicBatchWrapper86_f2133 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 31) = a (.virt 12808) - a (.virt 17211) := by
  have c9105 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9106 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9107 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_7
  simp only [← c9105, ← c9106, k3, ← c9107] at e_132_7
  have hr := e_132_7
  linear_combination hr

theorem publicBatchWrapper86_f2134 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 63) = a (.wire 66 19) * a (.wire 132 31) := by
  have c9108 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9109 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9110 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_15
  simp only [← c9108, ← c9109, ← c9110] at e_131_15
  have hr := e_131_15
  linear_combination hr

theorem publicBatchWrapper86_f2135 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 63) = a (.virt 200) := by
  have c9111 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9111

theorem publicBatchWrapper86_f2136 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 35) = a (.virt 12809) - a (.virt 17212) := by
  have c9112 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9113 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9114 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_8
  simp only [← c9112, ← c9113, k3, ← c9114] at e_132_8
  have hr := e_132_8
  linear_combination hr

theorem publicBatchWrapper86_f2137 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 67) = a (.wire 66 19) * a (.wire 132 35) := by
  have c9115 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9116 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9117 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_16
  simp only [← c9115, ← c9116, ← c9117] at e_131_16
  have hr := e_131_16
  linear_combination hr

theorem publicBatchWrapper86_f2138 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 67) = a (.virt 200) := by
  have c9118 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9118

theorem publicBatchWrapper86_f2139 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 39) = a (.virt 13003) - a (.virt 17206) := by
  have c9119 := (publicBatchWrapper86_copies284 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9120 := (publicBatchWrapper86_copies285 a h).1
  have c9121 := (publicBatchWrapper86_copies285 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_9
  simp only [← c9119, ← c9120, k3, ← c9121] at e_132_9
  have hr := e_132_9
  linear_combination hr

theorem publicBatchWrapper86_f2140 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 71) = a (.wire 66 55) * a (.wire 132 39) := by
  have c9122 := (publicBatchWrapper86_copies285 a h).2.2.1
  have c9123 := (publicBatchWrapper86_copies285 a h).2.2.2.1
  have c9124 := (publicBatchWrapper86_copies285 a h).2.2.2.2.1
  have e_131_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_17
  simp only [← c9122, ← c9123, ← c9124] at e_131_17
  have hr := e_131_17
  linear_combination hr

theorem publicBatchWrapper86_f2141 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 71) = a (.virt 200) := by
  have c9125 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.1
  exact c9125

theorem publicBatchWrapper86_f2142 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 43) = a (.virt 13004) - a (.virt 17207) := by
  have c9126 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.1
  have c9127 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.1
  have c9128 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_10
  simp only [← c9126, ← c9127, k3, ← c9128] at e_132_10
  have hr := e_132_10
  linear_combination hr

theorem publicBatchWrapper86_f2143 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 75) = a (.wire 66 55) * a (.wire 132 43) := by
  have c9129 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.1
  have c9130 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9131 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_18
  simp only [← c9129, ← c9130, ← c9131] at e_131_18
  have hr := e_131_18
  linear_combination hr

theorem publicBatchWrapper86_f2144 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 75) = a (.virt 200) := by
  have c9132 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9132

theorem publicBatchWrapper86_f2145 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 47) = a (.virt 13005) - a (.virt 17208) := by
  have c9133 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9134 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9135 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_11
  simp only [← c9133, ← c9134, k3, ← c9135] at e_132_11
  have hr := e_132_11
  linear_combination hr

theorem publicBatchWrapper86_f2146 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 79) = a (.wire 66 55) * a (.wire 132 47) := by
  have c9136 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9137 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9138 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_131_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row131 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_131_19
  simp only [← c9136, ← c9137, ← c9138] at e_131_19
  have hr := e_131_19
  linear_combination hr

theorem publicBatchWrapper86_f2147 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 131 79) = a (.virt 200) := by
  have c9139 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9139

theorem publicBatchWrapper86_f2148 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 51) = a (.virt 13006) - a (.virt 17209) := by
  have c9140 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9141 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9142 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_12
  simp only [← c9140, ← c9141, k3, ← c9142] at e_132_12
  have hr := e_132_12
  linear_combination hr

theorem publicBatchWrapper86_f2149 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 3) = a (.wire 66 55) * a (.wire 132 51) := by
  have c9143 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9144 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9145 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_0
  simp only [← c9143, ← c9144, ← c9145] at e_133_0
  have hr := e_133_0
  linear_combination hr

theorem publicBatchWrapper86_f2150 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 3) = a (.virt 200) := by
  have c9146 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9146

theorem publicBatchWrapper86_f2151 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 55) = a (.virt 13007) - a (.virt 17210) := by
  have c9147 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9148 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9149 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_13
  simp only [← c9147, ← c9148, k3, ← c9149] at e_132_13
  have hr := e_132_13
  linear_combination hr

theorem publicBatchWrapper86_f2152 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 7) = a (.wire 66 55) * a (.wire 132 55) := by
  have c9150 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9151 := (publicBatchWrapper86_copies285 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9152 := (publicBatchWrapper86_copies286 a h).1
  have e_133_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_1
  simp only [← c9150, ← c9151, ← c9152] at e_133_1
  have hr := e_133_1
  linear_combination hr

theorem publicBatchWrapper86_f2153 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 7) = a (.virt 200) := by
  have c9153 := (publicBatchWrapper86_copies286 a h).2.1
  exact c9153

theorem publicBatchWrapper86_f2154 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 59) = a (.virt 13008) - a (.virt 17211) := by
  have c9154 := (publicBatchWrapper86_copies286 a h).2.2.1
  have c9155 := (publicBatchWrapper86_copies286 a h).2.2.2.1
  have c9156 := (publicBatchWrapper86_copies286 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_14
  simp only [← c9154, ← c9155, k3, ← c9156] at e_132_14
  have hr := e_132_14
  linear_combination hr

theorem publicBatchWrapper86_f2155 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 11) = a (.wire 66 55) * a (.wire 132 59) := by
  have c9157 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.1
  have c9158 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.1
  have c9159 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.1
  have e_133_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_2
  simp only [← c9157, ← c9158, ← c9159] at e_133_2
  have hr := e_133_2
  linear_combination hr

theorem publicBatchWrapper86_f2156 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 11) = a (.virt 200) := by
  have c9160 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.1
  exact c9160

theorem publicBatchWrapper86_f2157 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 63) = a (.virt 13009) - a (.virt 17212) := by
  have c9161 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.1
  have c9162 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9163 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_15
  simp only [← c9161, ← c9162, k3, ← c9163] at e_132_15
  have hr := e_132_15
  linear_combination hr

theorem publicBatchWrapper86_f2158 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 15) = a (.wire 66 55) * a (.wire 132 63) := by
  have c9164 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9165 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9166 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_3
  simp only [← c9164, ← c9165, ← c9166] at e_133_3
  have hr := e_133_3
  linear_combination hr

theorem publicBatchWrapper86_f2159 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 15) = a (.virt 200) := by
  have c9167 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9167

theorem publicBatchWrapper86_f2160 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 67) = a (.virt 13203) - a (.virt 17206) := by
  have c9168 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9169 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9170 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_16
  simp only [← c9168, ← c9169, k3, ← c9170] at e_132_16
  have hr := e_132_16
  linear_combination hr

theorem publicBatchWrapper86_f2161 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 19) = a (.wire 68 11) * a (.wire 132 67) := by
  have c9171 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9172 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9173 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_4
  simp only [← c9171, ← c9172, ← c9173] at e_133_4
  have hr := e_133_4
  linear_combination hr

theorem publicBatchWrapper86_f2162 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 19) = a (.virt 200) := by
  have c9174 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9174

theorem publicBatchWrapper86_f2163 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 71) = a (.virt 13204) - a (.virt 17207) := by
  have c9175 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9176 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9177 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_17
  simp only [← c9175, ← c9176, k3, ← c9177] at e_132_17
  have hr := e_132_17
  linear_combination hr

theorem publicBatchWrapper86_f2164 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 23) = a (.wire 68 11) * a (.wire 132 71) := by
  have c9178 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9179 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9180 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_5
  simp only [← c9178, ← c9179, ← c9180] at e_133_5
  have hr := e_133_5
  linear_combination hr

theorem publicBatchWrapper86_f2165 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 23) = a (.virt 200) := by
  have c9181 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9181

theorem publicBatchWrapper86_f2166 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 75) = a (.virt 13205) - a (.virt 17208) := by
  have c9182 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9183 := (publicBatchWrapper86_copies286 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9184 := (publicBatchWrapper86_copies287 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_18
  simp only [← c9182, ← c9183, k3, ← c9184] at e_132_18
  have hr := e_132_18
  linear_combination hr

theorem publicBatchWrapper86_f2167 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 27) = a (.wire 68 11) * a (.wire 132 75) := by
  have c9185 := (publicBatchWrapper86_copies287 a h).2.1
  have c9186 := (publicBatchWrapper86_copies287 a h).2.2.1
  have c9187 := (publicBatchWrapper86_copies287 a h).2.2.2.1
  have e_133_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_6
  simp only [← c9185, ← c9186, ← c9187] at e_133_6
  have hr := e_133_6
  linear_combination hr

theorem publicBatchWrapper86_f2168 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 27) = a (.virt 200) := by
  have c9188 := (publicBatchWrapper86_copies287 a h).2.2.2.2.1
  exact c9188

theorem publicBatchWrapper86_f2169 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 132 79) = a (.virt 13206) - a (.virt 17209) := by
  have c9189 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.1
  have c9190 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.1
  have c9191 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_132_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row132 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_132_19
  simp only [← c9189, ← c9190, k3, ← c9191] at e_132_19
  have hr := e_132_19
  linear_combination hr

theorem publicBatchWrapper86_f2170 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 31) = a (.wire 68 11) * a (.wire 132 79) := by
  have c9192 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.1
  have c9193 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.1
  have c9194 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_133_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_7
  simp only [← c9192, ← c9193, ← c9194] at e_133_7
  have hr := e_133_7
  linear_combination hr

theorem publicBatchWrapper86_f2171 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 31) = a (.virt 200) := by
  have c9195 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c9195

theorem publicBatchWrapper86_f2172 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 3) = a (.virt 13207) - a (.virt 17210) := by
  have c9196 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9197 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9198 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_0
  simp only [← c9196, ← c9197, k3, ← c9198] at e_134_0
  have hr := e_134_0
  linear_combination hr

theorem publicBatchWrapper86_f2173 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 35) = a (.wire 68 11) * a (.wire 134 3) := by
  have c9199 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9200 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9201 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_8
  simp only [← c9199, ← c9200, ← c9201] at e_133_8
  have hr := e_133_8
  linear_combination hr

theorem publicBatchWrapper86_f2174 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 35) = a (.virt 200) := by
  have c9202 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9202

theorem publicBatchWrapper86_f2175 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 7) = a (.virt 13208) - a (.virt 17211) := by
  have c9203 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9204 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9205 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_1
  simp only [← c9203, ← c9204, k3, ← c9205] at e_134_1
  have hr := e_134_1
  linear_combination hr

theorem publicBatchWrapper86_f2176 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 39) = a (.wire 68 11) * a (.wire 134 7) := by
  have c9206 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9207 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9208 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_9
  simp only [← c9206, ← c9207, ← c9208] at e_133_9
  have hr := e_133_9
  linear_combination hr

theorem publicBatchWrapper86_f2177 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 39) = a (.virt 200) := by
  have c9209 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9209

theorem publicBatchWrapper86_f2178 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 11) = a (.virt 13209) - a (.virt 17212) := by
  have c9210 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9211 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9212 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_2
  simp only [← c9210, ← c9211, k3, ← c9212] at e_134_2
  have hr := e_134_2
  linear_combination hr

theorem publicBatchWrapper86_f2179 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 43) = a (.wire 68 11) * a (.wire 134 11) := by
  have c9213 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9214 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9215 := (publicBatchWrapper86_copies287 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_133_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_10
  simp only [← c9213, ← c9214, ← c9215] at e_133_10
  have hr := e_133_10
  linear_combination hr

theorem publicBatchWrapper86_f2180 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 43) = a (.virt 200) := by
  have c9216 := (publicBatchWrapper86_copies288 a h).1
  exact c9216

theorem publicBatchWrapper86_f2181 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 15) = a (.virt 13403) - a (.virt 17206) := by
  have c9217 := (publicBatchWrapper86_copies288 a h).2.1
  have c9218 := (publicBatchWrapper86_copies288 a h).2.2.1
  have c9219 := (publicBatchWrapper86_copies288 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_3
  simp only [← c9217, ← c9218, k3, ← c9219] at e_134_3
  have hr := e_134_3
  linear_combination hr

theorem publicBatchWrapper86_f2182 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 47) = a (.wire 68 47) * a (.wire 134 15) := by
  have c9220 := (publicBatchWrapper86_copies288 a h).2.2.2.2.1
  have c9221 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.1
  have c9222 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.1
  have e_133_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_11
  simp only [← c9220, ← c9221, ← c9222] at e_133_11
  have hr := e_133_11
  linear_combination hr

theorem publicBatchWrapper86_f2183 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 47) = a (.virt 200) := by
  have c9223 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.1
  exact c9223

theorem publicBatchWrapper86_f2184 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 19) = a (.virt 13404) - a (.virt 17207) := by
  have c9224 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.1
  have c9225 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.1
  have c9226 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_4
  simp only [← c9224, ← c9225, k3, ← c9226] at e_134_4
  have hr := e_134_4
  linear_combination hr

theorem publicBatchWrapper86_f2185 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 51) = a (.wire 68 47) * a (.wire 134 19) := by
  have c9227 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9228 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9229 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_12
  simp only [← c9227, ← c9228, ← c9229] at e_133_12
  have hr := e_133_12
  linear_combination hr

theorem publicBatchWrapper86_f2186 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 51) = a (.virt 200) := by
  have c9230 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9230

theorem publicBatchWrapper86_f2187 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 23) = a (.virt 13405) - a (.virt 17208) := by
  have c9231 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9232 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9233 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_5
  simp only [← c9231, ← c9232, k3, ← c9233] at e_134_5
  have hr := e_134_5
  linear_combination hr

theorem publicBatchWrapper86_f2188 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 55) = a (.wire 68 47) * a (.wire 134 23) := by
  have c9234 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9235 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9236 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_13
  simp only [← c9234, ← c9235, ← c9236] at e_133_13
  have hr := e_133_13
  linear_combination hr

theorem publicBatchWrapper86_f2189 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 55) = a (.virt 200) := by
  have c9237 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9237

theorem publicBatchWrapper86_f2190 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 27) = a (.virt 13406) - a (.virt 17209) := by
  have c9238 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9239 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9240 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_6
  simp only [← c9238, ← c9239, k3, ← c9240] at e_134_6
  have hr := e_134_6
  linear_combination hr

theorem publicBatchWrapper86_f2191 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 59) = a (.wire 68 47) * a (.wire 134 27) := by
  have c9241 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9242 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9243 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_14
  simp only [← c9241, ← c9242, ← c9243] at e_133_14
  have hr := e_133_14
  linear_combination hr

theorem publicBatchWrapper86_f2192 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 59) = a (.virt 200) := by
  have c9244 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9244

theorem publicBatchWrapper86_f2193 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 31) = a (.virt 13407) - a (.virt 17210) := by
  have c9245 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9246 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9247 := (publicBatchWrapper86_copies288 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_7
  simp only [← c9245, ← c9246, k3, ← c9247] at e_134_7
  have hr := e_134_7
  linear_combination hr

theorem publicBatchWrapper86_f2194 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 63) = a (.wire 68 47) * a (.wire 134 31) := by
  have c9248 := (publicBatchWrapper86_copies289 a h).1
  have c9249 := (publicBatchWrapper86_copies289 a h).2.1
  have c9250 := (publicBatchWrapper86_copies289 a h).2.2.1
  have e_133_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_15
  simp only [← c9248, ← c9249, ← c9250] at e_133_15
  have hr := e_133_15
  linear_combination hr

theorem publicBatchWrapper86_f2195 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 63) = a (.virt 200) := by
  have c9251 := (publicBatchWrapper86_copies289 a h).2.2.2.1
  exact c9251

theorem publicBatchWrapper86_f2196 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 35) = a (.virt 13408) - a (.virt 17211) := by
  have c9252 := (publicBatchWrapper86_copies289 a h).2.2.2.2.1
  have c9253 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.1
  have c9254 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_8
  simp only [← c9252, ← c9253, k3, ← c9254] at e_134_8
  have hr := e_134_8
  linear_combination hr

theorem publicBatchWrapper86_f2197 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 67) = a (.wire 68 47) * a (.wire 134 35) := by
  have c9255 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.1
  have c9256 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.1
  have c9257 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.1
  have e_133_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_16
  simp only [← c9255, ← c9256, ← c9257] at e_133_16
  have hr := e_133_16
  linear_combination hr

theorem publicBatchWrapper86_f2198 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 67) = a (.virt 200) := by
  have c9258 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c9258

theorem publicBatchWrapper86_f2199 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 39) = a (.virt 13409) - a (.virt 17212) := by
  have c9259 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9260 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9261 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_9
  simp only [← c9259, ← c9260, k3, ← c9261] at e_134_9
  have hr := e_134_9
  linear_combination hr

theorem publicBatchWrapper86_f2200 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 71) = a (.wire 68 47) * a (.wire 134 39) := by
  have c9262 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9263 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9264 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_17
  simp only [← c9262, ← c9263, ← c9264] at e_133_17
  have hr := e_133_17
  linear_combination hr

theorem publicBatchWrapper86_f2201 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 71) = a (.virt 200) := by
  have c9265 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9265

theorem publicBatchWrapper86_f2202 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 43) = a (.virt 13603) - a (.virt 17206) := by
  have c9266 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9267 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9268 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_10
  simp only [← c9266, ← c9267, k3, ← c9268] at e_134_10
  have hr := e_134_10
  linear_combination hr

theorem publicBatchWrapper86_f2203 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 75) = a (.wire 70 3) * a (.wire 134 43) := by
  have c9269 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9270 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9271 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_18
  simp only [← c9269, ← c9270, ← c9271] at e_133_18
  have hr := e_133_18
  linear_combination hr

theorem publicBatchWrapper86_f2204 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 75) = a (.virt 200) := by
  have c9272 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9272

theorem publicBatchWrapper86_f2205 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 47) = a (.virt 13604) - a (.virt 17207) := by
  have c9273 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9274 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9275 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_11
  simp only [← c9273, ← c9274, k3, ← c9275] at e_134_11
  have hr := e_134_11
  linear_combination hr

theorem publicBatchWrapper86_f2206 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 79) = a (.wire 70 3) * a (.wire 134 47) := by
  have c9276 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9277 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9278 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_133_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row133 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_133_19
  simp only [← c9276, ← c9277, ← c9278] at e_133_19
  have hr := e_133_19
  linear_combination hr

theorem publicBatchWrapper86_f2207 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 133 79) = a (.virt 200) := by
  have c9279 := (publicBatchWrapper86_copies289 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c9279

theorem publicBatchWrapper86_f2208 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 51) = a (.virt 13605) - a (.virt 17208) := by
  have c9280 := (publicBatchWrapper86_copies290 a h).1
  have c9281 := (publicBatchWrapper86_copies290 a h).2.1
  have c9282 := (publicBatchWrapper86_copies290 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_12
  simp only [← c9280, ← c9281, k3, ← c9282] at e_134_12
  have hr := e_134_12
  linear_combination hr

theorem publicBatchWrapper86_f2209 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 3) = a (.wire 70 3) * a (.wire 134 51) := by
  have c9283 := (publicBatchWrapper86_copies290 a h).2.2.2.1
  have c9284 := (publicBatchWrapper86_copies290 a h).2.2.2.2.1
  have c9285 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.1
  have e_135_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_0
  simp only [← c9283, ← c9284, ← c9285] at e_135_0
  have hr := e_135_0
  linear_combination hr

theorem publicBatchWrapper86_f2210 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 3) = a (.virt 200) := by
  have c9286 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.1
  exact c9286

theorem publicBatchWrapper86_f2211 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 55) = a (.virt 13606) - a (.virt 17209) := by
  have c9287 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.1
  have c9288 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.1
  have c9289 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_13
  simp only [← c9287, ← c9288, k3, ← c9289] at e_134_13
  have hr := e_134_13
  linear_combination hr

theorem publicBatchWrapper86_f2212 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 7) = a (.wire 70 3) * a (.wire 134 55) := by
  have c9290 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9291 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9292 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_1
  simp only [← c9290, ← c9291, ← c9292] at e_135_1
  have hr := e_135_1
  linear_combination hr

theorem publicBatchWrapper86_f2213 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 7) = a (.virt 200) := by
  have c9293 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9293

theorem publicBatchWrapper86_f2214 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 59) = a (.virt 13607) - a (.virt 17210) := by
  have c9294 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9295 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9296 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_14
  simp only [← c9294, ← c9295, k3, ← c9296] at e_134_14
  have hr := e_134_14
  linear_combination hr

theorem publicBatchWrapper86_f2215 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 11) = a (.wire 70 3) * a (.wire 134 59) := by
  have c9297 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9298 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9299 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_2
  simp only [← c9297, ← c9298, ← c9299] at e_135_2
  have hr := e_135_2
  linear_combination hr

theorem publicBatchWrapper86_f2216 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 11) = a (.virt 200) := by
  have c9300 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9300

theorem publicBatchWrapper86_f2217 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 63) = a (.virt 13608) - a (.virt 17211) := by
  have c9301 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9302 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9303 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_15
  simp only [← c9301, ← c9302, k3, ← c9303] at e_134_15
  have hr := e_134_15
  linear_combination hr

theorem publicBatchWrapper86_f2218 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 15) = a (.wire 70 3) * a (.wire 134 63) := by
  have c9304 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9305 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9306 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_3
  simp only [← c9304, ← c9305, ← c9306] at e_135_3
  have hr := e_135_3
  linear_combination hr

theorem publicBatchWrapper86_f2219 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 15) = a (.virt 200) := by
  have c9307 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9307

theorem publicBatchWrapper86_f2220 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 67) = a (.virt 13609) - a (.virt 17212) := by
  have c9308 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9309 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9310 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_16
  simp only [← c9308, ← c9309, k3, ← c9310] at e_134_16
  have hr := e_134_16
  linear_combination hr

theorem publicBatchWrapper86_f2221 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 19) = a (.wire 70 3) * a (.wire 134 67) := by
  have c9311 := (publicBatchWrapper86_copies290 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9312 := (publicBatchWrapper86_copies291 a h).1
  have c9313 := (publicBatchWrapper86_copies291 a h).2.1
  have e_135_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_4
  simp only [← c9311, ← c9312, ← c9313] at e_135_4
  have hr := e_135_4
  linear_combination hr

theorem publicBatchWrapper86_f2222 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 19) = a (.virt 200) := by
  have c9314 := (publicBatchWrapper86_copies291 a h).2.2.1
  exact c9314

theorem publicBatchWrapper86_f2223 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 71) = a (.virt 13803) - a (.virt 17206) := by
  have c9315 := (publicBatchWrapper86_copies291 a h).2.2.2.1
  have c9316 := (publicBatchWrapper86_copies291 a h).2.2.2.2.1
  have c9317 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_17
  simp only [← c9315, ← c9316, k3, ← c9317] at e_134_17
  have hr := e_134_17
  linear_combination hr

theorem publicBatchWrapper86_f2224 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 23) = a (.wire 70 39) * a (.wire 134 71) := by
  have c9318 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.1
  have c9319 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.1
  have c9320 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.1
  have e_135_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_5
  simp only [← c9318, ← c9319, ← c9320] at e_135_5
  have hr := e_135_5
  linear_combination hr

theorem publicBatchWrapper86_f2225 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 23) = a (.virt 200) := by
  have c9321 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.1
  exact c9321

theorem publicBatchWrapper86_f2226 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 75) = a (.virt 13804) - a (.virt 17207) := by
  have c9322 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9323 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9324 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_18
  simp only [← c9322, ← c9323, k3, ← c9324] at e_134_18
  have hr := e_134_18
  linear_combination hr

theorem publicBatchWrapper86_f2227 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 27) = a (.wire 70 39) * a (.wire 134 75) := by
  have c9325 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9326 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9327 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_6
  simp only [← c9325, ← c9326, ← c9327] at e_135_6
  have hr := e_135_6
  linear_combination hr

theorem publicBatchWrapper86_f2228 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 27) = a (.virt 200) := by
  have c9328 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9328

theorem publicBatchWrapper86_f2229 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 134 79) = a (.virt 13805) - a (.virt 17208) := by
  have c9329 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9330 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9331 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_134_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row134 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_134_19
  simp only [← c9329, ← c9330, k3, ← c9331] at e_134_19
  have hr := e_134_19
  linear_combination hr

theorem publicBatchWrapper86_f2230 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 31) = a (.wire 70 39) * a (.wire 134 79) := by
  have c9332 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9333 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9334 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_7
  simp only [← c9332, ← c9333, ← c9334] at e_135_7
  have hr := e_135_7
  linear_combination hr

theorem publicBatchWrapper86_f2231 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 31) = a (.virt 200) := by
  have c9335 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9335

theorem publicBatchWrapper86_f2232 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 3) = a (.virt 13806) - a (.virt 17209) := by
  have c9336 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9337 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9338 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_0
  simp only [← c9336, ← c9337, k3, ← c9338] at e_136_0
  have hr := e_136_0
  linear_combination hr

theorem publicBatchWrapper86_f2233 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 35) = a (.wire 70 39) * a (.wire 136 3) := by
  have c9339 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9340 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9341 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_8
  simp only [← c9339, ← c9340, ← c9341] at e_135_8
  have hr := e_135_8
  linear_combination hr

theorem publicBatchWrapper86_f2234 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 35) = a (.virt 200) := by
  have c9342 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9342

theorem publicBatchWrapper86_f2235 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 7) = a (.virt 13807) - a (.virt 17210) := by
  have c9343 := (publicBatchWrapper86_copies291 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9344 := (publicBatchWrapper86_copies292 a h).1
  have c9345 := (publicBatchWrapper86_copies292 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_1
  simp only [← c9343, ← c9344, k3, ← c9345] at e_136_1
  have hr := e_136_1
  linear_combination hr

theorem publicBatchWrapper86_f2236 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 39) = a (.wire 70 39) * a (.wire 136 7) := by
  have c9346 := (publicBatchWrapper86_copies292 a h).2.2.1
  have c9347 := (publicBatchWrapper86_copies292 a h).2.2.2.1
  have c9348 := (publicBatchWrapper86_copies292 a h).2.2.2.2.1
  have e_135_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_9
  simp only [← c9346, ← c9347, ← c9348] at e_135_9
  have hr := e_135_9
  linear_combination hr

theorem publicBatchWrapper86_f2237 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 39) = a (.virt 200) := by
  have c9349 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.1
  exact c9349

theorem publicBatchWrapper86_f2238 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 11) = a (.virt 13808) - a (.virt 17211) := by
  have c9350 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.1
  have c9351 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.1
  have c9352 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_2
  simp only [← c9350, ← c9351, k3, ← c9352] at e_136_2
  have hr := e_136_2
  linear_combination hr

theorem publicBatchWrapper86_f2239 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 43) = a (.wire 70 39) * a (.wire 136 11) := by
  have c9353 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.1
  have c9354 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9355 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_10
  simp only [← c9353, ← c9354, ← c9355] at e_135_10
  have hr := e_135_10
  linear_combination hr

theorem publicBatchWrapper86_f2240 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 43) = a (.virt 200) := by
  have c9356 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9356

theorem publicBatchWrapper86_f2241 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 15) = a (.virt 13809) - a (.virt 17212) := by
  have c9357 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9358 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9359 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_3
  simp only [← c9357, ← c9358, k3, ← c9359] at e_136_3
  have hr := e_136_3
  linear_combination hr

theorem publicBatchWrapper86_f2242 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 47) = a (.wire 70 39) * a (.wire 136 15) := by
  have c9360 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9361 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9362 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_11
  simp only [← c9360, ← c9361, ← c9362] at e_135_11
  have hr := e_135_11
  linear_combination hr

theorem publicBatchWrapper86_f2243 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 47) = a (.virt 200) := by
  have c9363 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9363

theorem publicBatchWrapper86_f2244 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 19) = a (.virt 14003) - a (.virt 17206) := by
  have c9364 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9365 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9366 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_4
  simp only [← c9364, ← c9365, k3, ← c9366] at e_136_4
  have hr := e_136_4
  linear_combination hr

theorem publicBatchWrapper86_f2245 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 51) = a (.wire 70 75) * a (.wire 136 19) := by
  have c9367 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9368 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9369 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_12
  simp only [← c9367, ← c9368, ← c9369] at e_135_12
  have hr := e_135_12
  linear_combination hr

theorem publicBatchWrapper86_f2246 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 51) = a (.virt 200) := by
  have c9370 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9370

theorem publicBatchWrapper86_f2247 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 23) = a (.virt 14004) - a (.virt 17207) := by
  have c9371 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9372 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9373 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_5
  simp only [← c9371, ← c9372, k3, ← c9373] at e_136_5
  have hr := e_136_5
  linear_combination hr

theorem publicBatchWrapper86_f2248 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 55) = a (.wire 70 75) * a (.wire 136 23) := by
  have c9374 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9375 := (publicBatchWrapper86_copies292 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9376 := (publicBatchWrapper86_copies293 a h).1
  have e_135_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_13
  simp only [← c9374, ← c9375, ← c9376] at e_135_13
  have hr := e_135_13
  linear_combination hr

theorem publicBatchWrapper86_f2249 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 55) = a (.virt 200) := by
  have c9377 := (publicBatchWrapper86_copies293 a h).2.1
  exact c9377

theorem publicBatchWrapper86_f2250 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 27) = a (.virt 14005) - a (.virt 17208) := by
  have c9378 := (publicBatchWrapper86_copies293 a h).2.2.1
  have c9379 := (publicBatchWrapper86_copies293 a h).2.2.2.1
  have c9380 := (publicBatchWrapper86_copies293 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_6
  simp only [← c9378, ← c9379, k3, ← c9380] at e_136_6
  have hr := e_136_6
  linear_combination hr

theorem publicBatchWrapper86_f2251 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 59) = a (.wire 70 75) * a (.wire 136 27) := by
  have c9381 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.1
  have c9382 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.1
  have c9383 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.1
  have e_135_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_14
  simp only [← c9381, ← c9382, ← c9383] at e_135_14
  have hr := e_135_14
  linear_combination hr

theorem publicBatchWrapper86_f2252 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 59) = a (.virt 200) := by
  have c9384 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.1
  exact c9384

theorem publicBatchWrapper86_f2253 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 31) = a (.virt 14006) - a (.virt 17209) := by
  have c9385 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.1
  have c9386 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9387 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_7
  simp only [← c9385, ← c9386, k3, ← c9387] at e_136_7
  have hr := e_136_7
  linear_combination hr

theorem publicBatchWrapper86_f2254 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 63) = a (.wire 70 75) * a (.wire 136 31) := by
  have c9388 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9389 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9390 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_15
  simp only [← c9388, ← c9389, ← c9390] at e_135_15
  have hr := e_135_15
  linear_combination hr

theorem publicBatchWrapper86_f2255 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 63) = a (.virt 200) := by
  have c9391 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9391

theorem publicBatchWrapper86_f2256 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 35) = a (.virt 14007) - a (.virt 17210) := by
  have c9392 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9393 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9394 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_8
  simp only [← c9392, ← c9393, k3, ← c9394] at e_136_8
  have hr := e_136_8
  linear_combination hr

theorem publicBatchWrapper86_f2257 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 67) = a (.wire 70 75) * a (.wire 136 35) := by
  have c9395 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9396 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9397 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_16
  simp only [← c9395, ← c9396, ← c9397] at e_135_16
  have hr := e_135_16
  linear_combination hr

theorem publicBatchWrapper86_f2258 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 67) = a (.virt 200) := by
  have c9398 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9398

theorem publicBatchWrapper86_f2259 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 39) = a (.virt 14008) - a (.virt 17211) := by
  have c9399 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9400 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9401 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_9
  simp only [← c9399, ← c9400, k3, ← c9401] at e_136_9
  have hr := e_136_9
  linear_combination hr

theorem publicBatchWrapper86_f2260 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 71) = a (.wire 70 75) * a (.wire 136 39) := by
  have c9402 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9403 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9404 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_135_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_17
  simp only [← c9402, ← c9403, ← c9404] at e_135_17
  have hr := e_135_17
  linear_combination hr

theorem publicBatchWrapper86_f2261 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 71) = a (.virt 200) := by
  have c9405 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9405

theorem publicBatchWrapper86_f2262 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 43) = a (.virt 14009) - a (.virt 17212) := by
  have c9406 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9407 := (publicBatchWrapper86_copies293 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9408 := (publicBatchWrapper86_copies294 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_10
  simp only [← c9406, ← c9407, k3, ← c9408] at e_136_10
  have hr := e_136_10
  linear_combination hr

theorem publicBatchWrapper86_f2263 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 75) = a (.wire 70 75) * a (.wire 136 43) := by
  have c9409 := (publicBatchWrapper86_copies294 a h).2.1
  have c9410 := (publicBatchWrapper86_copies294 a h).2.2.1
  have c9411 := (publicBatchWrapper86_copies294 a h).2.2.2.1
  have e_135_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_18
  simp only [← c9409, ← c9410, ← c9411] at e_135_18
  have hr := e_135_18
  linear_combination hr

theorem publicBatchWrapper86_f2264 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 75) = a (.virt 200) := by
  have c9412 := (publicBatchWrapper86_copies294 a h).2.2.2.2.1
  exact c9412

theorem publicBatchWrapper86_f2265 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 47) = a (.virt 14203) - a (.virt 17206) := by
  have c9413 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.1
  have c9414 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.1
  have c9415 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_11
  simp only [← c9413, ← c9414, k3, ← c9415] at e_136_11
  have hr := e_136_11
  linear_combination hr

theorem publicBatchWrapper86_f2266 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 79) = a (.wire 72 31) * a (.wire 136 47) := by
  have c9416 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.1
  have c9417 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.1
  have c9418 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_135_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row135 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_135_19
  simp only [← c9416, ← c9417, ← c9418] at e_135_19
  have hr := e_135_19
  linear_combination hr

theorem publicBatchWrapper86_f2267 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 135 79) = a (.virt 200) := by
  have c9419 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c9419

theorem publicBatchWrapper86_f2268 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 51) = a (.virt 14204) - a (.virt 17207) := by
  have c9420 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9421 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9422 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_12
  simp only [← c9420, ← c9421, k3, ← c9422] at e_136_12
  have hr := e_136_12
  linear_combination hr

theorem publicBatchWrapper86_f2269 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 3) = a (.wire 72 31) * a (.wire 136 51) := by
  have c9423 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9424 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9425 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_0
  simp only [← c9423, ← c9424, ← c9425] at e_137_0
  have hr := e_137_0
  linear_combination hr

theorem publicBatchWrapper86_f2270 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 3) = a (.virt 200) := by
  have c9426 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9426

theorem publicBatchWrapper86_f2271 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 55) = a (.virt 14205) - a (.virt 17208) := by
  have c9427 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9428 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9429 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_13
  simp only [← c9427, ← c9428, k3, ← c9429] at e_136_13
  have hr := e_136_13
  linear_combination hr

theorem publicBatchWrapper86_f2272 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 7) = a (.wire 72 31) * a (.wire 136 55) := by
  have c9430 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9431 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9432 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_1
  simp only [← c9430, ← c9431, ← c9432] at e_137_1
  have hr := e_137_1
  linear_combination hr

theorem publicBatchWrapper86_f2273 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 7) = a (.virt 200) := by
  have c9433 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9433

theorem publicBatchWrapper86_f2274 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 59) = a (.virt 14206) - a (.virt 17209) := by
  have c9434 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9435 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9436 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_14
  simp only [← c9434, ← c9435, k3, ← c9436] at e_136_14
  have hr := e_136_14
  linear_combination hr

theorem publicBatchWrapper86_f2275 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 11) = a (.wire 72 31) * a (.wire 136 59) := by
  have c9437 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9438 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9439 := (publicBatchWrapper86_copies294 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_137_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_2
  simp only [← c9437, ← c9438, ← c9439] at e_137_2
  have hr := e_137_2
  linear_combination hr

theorem publicBatchWrapper86_f2276 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 11) = a (.virt 200) := by
  have c9440 := (publicBatchWrapper86_copies295 a h).1
  exact c9440

theorem publicBatchWrapper86_f2277 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 63) = a (.virt 14207) - a (.virt 17210) := by
  have c9441 := (publicBatchWrapper86_copies295 a h).2.1
  have c9442 := (publicBatchWrapper86_copies295 a h).2.2.1
  have c9443 := (publicBatchWrapper86_copies295 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_15
  simp only [← c9441, ← c9442, k3, ← c9443] at e_136_15
  have hr := e_136_15
  linear_combination hr

theorem publicBatchWrapper86_f2278 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 15) = a (.wire 72 31) * a (.wire 136 63) := by
  have c9444 := (publicBatchWrapper86_copies295 a h).2.2.2.2.1
  have c9445 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.1
  have c9446 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.1
  have e_137_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_3
  simp only [← c9444, ← c9445, ← c9446] at e_137_3
  have hr := e_137_3
  linear_combination hr

theorem publicBatchWrapper86_f2279 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 15) = a (.virt 200) := by
  have c9447 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.1
  exact c9447

theorem publicBatchWrapper86_f2280 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 67) = a (.virt 14208) - a (.virt 17211) := by
  have c9448 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.1
  have c9449 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.1
  have c9450 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_16
  simp only [← c9448, ← c9449, k3, ← c9450] at e_136_16
  have hr := e_136_16
  linear_combination hr

theorem publicBatchWrapper86_f2281 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 19) = a (.wire 72 31) * a (.wire 136 67) := by
  have c9451 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9452 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9453 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_4
  simp only [← c9451, ← c9452, ← c9453] at e_137_4
  have hr := e_137_4
  linear_combination hr

theorem publicBatchWrapper86_f2282 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 19) = a (.virt 200) := by
  have c9454 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9454

theorem publicBatchWrapper86_f2283 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 71) = a (.virt 14209) - a (.virt 17212) := by
  have c9455 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9456 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9457 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_17
  simp only [← c9455, ← c9456, k3, ← c9457] at e_136_17
  have hr := e_136_17
  linear_combination hr

theorem publicBatchWrapper86_f2284 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 23) = a (.wire 72 31) * a (.wire 136 71) := by
  have c9458 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9459 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9460 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_5
  simp only [← c9458, ← c9459, ← c9460] at e_137_5
  have hr := e_137_5
  linear_combination hr

theorem publicBatchWrapper86_f2285 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 23) = a (.virt 200) := by
  have c9461 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9461

theorem publicBatchWrapper86_f2286 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 75) = a (.virt 14403) - a (.virt 17206) := by
  have c9462 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9463 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9464 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_18
  simp only [← c9462, ← c9463, k3, ← c9464] at e_136_18
  have hr := e_136_18
  linear_combination hr

theorem publicBatchWrapper86_f2287 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 27) = a (.wire 72 67) * a (.wire 136 75) := by
  have c9465 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9466 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9467 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_6
  simp only [← c9465, ← c9466, ← c9467] at e_137_6
  have hr := e_137_6
  linear_combination hr

theorem publicBatchWrapper86_f2288 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 27) = a (.virt 200) := by
  have c9468 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9468

theorem publicBatchWrapper86_f2289 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 136 79) = a (.virt 14404) - a (.virt 17207) := by
  have c9469 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9470 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9471 := (publicBatchWrapper86_copies295 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_136_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row136 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_136_19
  simp only [← c9469, ← c9470, k3, ← c9471] at e_136_19
  have hr := e_136_19
  linear_combination hr

theorem publicBatchWrapper86_f2290 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 31) = a (.wire 72 67) * a (.wire 136 79) := by
  have c9472 := (publicBatchWrapper86_copies296 a h).1
  have c9473 := (publicBatchWrapper86_copies296 a h).2.1
  have c9474 := (publicBatchWrapper86_copies296 a h).2.2.1
  have e_137_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_7
  simp only [← c9472, ← c9473, ← c9474] at e_137_7
  have hr := e_137_7
  linear_combination hr

theorem publicBatchWrapper86_f2291 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 31) = a (.virt 200) := by
  have c9475 := (publicBatchWrapper86_copies296 a h).2.2.2.1
  exact c9475

theorem publicBatchWrapper86_f2292 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 3) = a (.virt 14405) - a (.virt 17208) := by
  have c9476 := (publicBatchWrapper86_copies296 a h).2.2.2.2.1
  have c9477 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.1
  have c9478 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_0
  simp only [← c9476, ← c9477, k3, ← c9478] at e_138_0
  have hr := e_138_0
  linear_combination hr

theorem publicBatchWrapper86_f2293 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 35) = a (.wire 72 67) * a (.wire 138 3) := by
  have c9479 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.1
  have c9480 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.1
  have c9481 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.1
  have e_137_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_8
  simp only [← c9479, ← c9480, ← c9481] at e_137_8
  have hr := e_137_8
  linear_combination hr

theorem publicBatchWrapper86_f2294 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 35) = a (.virt 200) := by
  have c9482 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c9482

theorem publicBatchWrapper86_f2295 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 7) = a (.virt 14406) - a (.virt 17209) := by
  have c9483 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9484 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9485 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_1
  simp only [← c9483, ← c9484, k3, ← c9485] at e_138_1
  have hr := e_138_1
  linear_combination hr

theorem publicBatchWrapper86_f2296 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 39) = a (.wire 72 67) * a (.wire 138 7) := by
  have c9486 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9487 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9488 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_9
  simp only [← c9486, ← c9487, ← c9488] at e_137_9
  have hr := e_137_9
  linear_combination hr

theorem publicBatchWrapper86_f2297 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 39) = a (.virt 200) := by
  have c9489 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9489

theorem publicBatchWrapper86_f2298 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 11) = a (.virt 14407) - a (.virt 17210) := by
  have c9490 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9491 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9492 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_2
  simp only [← c9490, ← c9491, k3, ← c9492] at e_138_2
  have hr := e_138_2
  linear_combination hr

theorem publicBatchWrapper86_f2299 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 43) = a (.wire 72 67) * a (.wire 138 11) := by
  have c9493 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9494 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9495 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_10
  simp only [← c9493, ← c9494, ← c9495] at e_137_10
  have hr := e_137_10
  linear_combination hr

theorem publicBatchWrapper86_f2300 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 43) = a (.virt 200) := by
  have c9496 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9496

theorem publicBatchWrapper86_f2301 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 15) = a (.virt 14408) - a (.virt 17211) := by
  have c9497 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9498 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9499 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_3
  simp only [← c9497, ← c9498, k3, ← c9499] at e_138_3
  have hr := e_138_3
  linear_combination hr

theorem publicBatchWrapper86_f2302 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 47) = a (.wire 72 67) * a (.wire 138 15) := by
  have c9500 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9501 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9502 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_11
  simp only [← c9500, ← c9501, ← c9502] at e_137_11
  have hr := e_137_11
  linear_combination hr

theorem publicBatchWrapper86_f2303 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 47) = a (.virt 200) := by
  have c9503 := (publicBatchWrapper86_copies296 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c9503

theorem publicBatchWrapper86_f2304 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 19) = a (.virt 14409) - a (.virt 17212) := by
  have c9504 := (publicBatchWrapper86_copies297 a h).1
  have c9505 := (publicBatchWrapper86_copies297 a h).2.1
  have c9506 := (publicBatchWrapper86_copies297 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_4
  simp only [← c9504, ← c9505, k3, ← c9506] at e_138_4
  have hr := e_138_4
  linear_combination hr

theorem publicBatchWrapper86_f2305 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 51) = a (.wire 72 67) * a (.wire 138 19) := by
  have c9507 := (publicBatchWrapper86_copies297 a h).2.2.2.1
  have c9508 := (publicBatchWrapper86_copies297 a h).2.2.2.2.1
  have c9509 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.1
  have e_137_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_12
  simp only [← c9507, ← c9508, ← c9509] at e_137_12
  have hr := e_137_12
  linear_combination hr

theorem publicBatchWrapper86_f2306 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 51) = a (.virt 200) := by
  have c9510 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.1
  exact c9510

theorem publicBatchWrapper86_f2307 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 23) = a (.virt 14603) - a (.virt 17206) := by
  have c9511 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.1
  have c9512 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.1
  have c9513 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_5
  simp only [← c9511, ← c9512, k3, ← c9513] at e_138_5
  have hr := e_138_5
  linear_combination hr

theorem publicBatchWrapper86_f2308 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 55) = a (.wire 75 23) * a (.wire 138 23) := by
  have c9514 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9515 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9516 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_13
  simp only [← c9514, ← c9515, ← c9516] at e_137_13
  have hr := e_137_13
  linear_combination hr

theorem publicBatchWrapper86_f2309 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 55) = a (.virt 200) := by
  have c9517 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9517

theorem publicBatchWrapper86_f2310 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 27) = a (.virt 14604) - a (.virt 17207) := by
  have c9518 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9519 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9520 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_6
  simp only [← c9518, ← c9519, k3, ← c9520] at e_138_6
  have hr := e_138_6
  linear_combination hr

theorem publicBatchWrapper86_f2311 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 59) = a (.wire 75 23) * a (.wire 138 27) := by
  have c9521 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9522 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9523 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_14
  simp only [← c9521, ← c9522, ← c9523] at e_137_14
  have hr := e_137_14
  linear_combination hr

theorem publicBatchWrapper86_f2312 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 59) = a (.virt 200) := by
  have c9524 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9524

theorem publicBatchWrapper86_f2313 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 31) = a (.virt 14605) - a (.virt 17208) := by
  have c9525 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9526 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9527 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_7
  simp only [← c9525, ← c9526, k3, ← c9527] at e_138_7
  have hr := e_138_7
  linear_combination hr

theorem publicBatchWrapper86_f2314 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 63) = a (.wire 75 23) * a (.wire 138 31) := by
  have c9528 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9529 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9530 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_15
  simp only [← c9528, ← c9529, ← c9530] at e_137_15
  have hr := e_137_15
  linear_combination hr

theorem publicBatchWrapper86_f2315 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 63) = a (.virt 200) := by
  have c9531 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9531

theorem publicBatchWrapper86_f2316 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 35) = a (.virt 14606) - a (.virt 17209) := by
  have c9532 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9533 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9534 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_8
  simp only [← c9532, ← c9533, k3, ← c9534] at e_138_8
  have hr := e_138_8
  linear_combination hr

theorem publicBatchWrapper86_f2317 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 67) = a (.wire 75 23) * a (.wire 138 35) := by
  have c9535 := (publicBatchWrapper86_copies297 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9536 := (publicBatchWrapper86_copies298 a h).1
  have c9537 := (publicBatchWrapper86_copies298 a h).2.1
  have e_137_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_16
  simp only [← c9535, ← c9536, ← c9537] at e_137_16
  have hr := e_137_16
  linear_combination hr

theorem publicBatchWrapper86_f2318 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 67) = a (.virt 200) := by
  have c9538 := (publicBatchWrapper86_copies298 a h).2.2.1
  exact c9538

theorem publicBatchWrapper86_f2319 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 39) = a (.virt 14607) - a (.virt 17210) := by
  have c9539 := (publicBatchWrapper86_copies298 a h).2.2.2.1
  have c9540 := (publicBatchWrapper86_copies298 a h).2.2.2.2.1
  have c9541 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_9
  simp only [← c9539, ← c9540, k3, ← c9541] at e_138_9
  have hr := e_138_9
  linear_combination hr

theorem publicBatchWrapper86_f2320 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 71) = a (.wire 75 23) * a (.wire 138 39) := by
  have c9542 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.1
  have c9543 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.1
  have c9544 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.1
  have e_137_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_17
  simp only [← c9542, ← c9543, ← c9544] at e_137_17
  have hr := e_137_17
  linear_combination hr

theorem publicBatchWrapper86_f2321 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 71) = a (.virt 200) := by
  have c9545 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.1
  exact c9545

theorem publicBatchWrapper86_f2322 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 43) = a (.virt 14608) - a (.virt 17211) := by
  have c9546 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9547 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9548 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_10
  simp only [← c9546, ← c9547, k3, ← c9548] at e_138_10
  have hr := e_138_10
  linear_combination hr

theorem publicBatchWrapper86_f2323 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 75) = a (.wire 75 23) * a (.wire 138 43) := by
  have c9549 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9550 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9551 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_18
  simp only [← c9549, ← c9550, ← c9551] at e_137_18
  have hr := e_137_18
  linear_combination hr

theorem publicBatchWrapper86_f2324 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 75) = a (.virt 200) := by
  have c9552 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9552

theorem publicBatchWrapper86_f2325 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 47) = a (.virt 14609) - a (.virt 17212) := by
  have c9553 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9554 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9555 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_11
  simp only [← c9553, ← c9554, k3, ← c9555] at e_138_11
  have hr := e_138_11
  linear_combination hr

theorem publicBatchWrapper86_f2326 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 79) = a (.wire 75 23) * a (.wire 138 47) := by
  have c9556 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9557 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9558 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_137_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row137 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_137_19
  simp only [← c9556, ← c9557, ← c9558] at e_137_19
  have hr := e_137_19
  linear_combination hr

theorem publicBatchWrapper86_f2327 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 137 79) = a (.virt 200) := by
  have c9559 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9559

theorem publicBatchWrapper86_f2328 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 51) = a (.virt 14803) - a (.virt 17206) := by
  have c9560 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9561 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9562 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_12
  simp only [← c9560, ← c9561, k3, ← c9562] at e_138_12
  have hr := e_138_12
  linear_combination hr

theorem publicBatchWrapper86_f2329 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 3) = a (.wire 75 59) * a (.wire 138 51) := by
  have c9563 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9564 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9565 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_0
  simp only [← c9563, ← c9564, ← c9565] at e_139_0
  have hr := e_139_0
  linear_combination hr

theorem publicBatchWrapper86_f2330 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 3) = a (.virt 200) := by
  have c9566 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9566

theorem publicBatchWrapper86_f2331 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 55) = a (.virt 14804) - a (.virt 17207) := by
  have c9567 := (publicBatchWrapper86_copies298 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9568 := (publicBatchWrapper86_copies299 a h).1
  have c9569 := (publicBatchWrapper86_copies299 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_13
  simp only [← c9567, ← c9568, k3, ← c9569] at e_138_13
  have hr := e_138_13
  linear_combination hr

theorem publicBatchWrapper86_f2332 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 7) = a (.wire 75 59) * a (.wire 138 55) := by
  have c9570 := (publicBatchWrapper86_copies299 a h).2.2.1
  have c9571 := (publicBatchWrapper86_copies299 a h).2.2.2.1
  have c9572 := (publicBatchWrapper86_copies299 a h).2.2.2.2.1
  have e_139_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_1
  simp only [← c9570, ← c9571, ← c9572] at e_139_1
  have hr := e_139_1
  linear_combination hr

theorem publicBatchWrapper86_f2333 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 7) = a (.virt 200) := by
  have c9573 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.1
  exact c9573

theorem publicBatchWrapper86_f2334 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 59) = a (.virt 14805) - a (.virt 17208) := by
  have c9574 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.1
  have c9575 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.1
  have c9576 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_14
  simp only [← c9574, ← c9575, k3, ← c9576] at e_138_14
  have hr := e_138_14
  linear_combination hr

theorem publicBatchWrapper86_f2335 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 11) = a (.wire 75 59) * a (.wire 138 59) := by
  have c9577 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.1
  have c9578 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9579 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_2
  simp only [← c9577, ← c9578, ← c9579] at e_139_2
  have hr := e_139_2
  linear_combination hr

theorem publicBatchWrapper86_f2336 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 11) = a (.virt 200) := by
  have c9580 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9580

theorem publicBatchWrapper86_f2337 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 63) = a (.virt 14806) - a (.virt 17209) := by
  have c9581 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9582 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9583 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_15
  simp only [← c9581, ← c9582, k3, ← c9583] at e_138_15
  have hr := e_138_15
  linear_combination hr

theorem publicBatchWrapper86_f2338 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 15) = a (.wire 75 59) * a (.wire 138 63) := by
  have c9584 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9585 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9586 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_3
  simp only [← c9584, ← c9585, ← c9586] at e_139_3
  have hr := e_139_3
  linear_combination hr

theorem publicBatchWrapper86_f2339 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 15) = a (.virt 200) := by
  have c9587 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9587

theorem publicBatchWrapper86_f2340 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 67) = a (.virt 14807) - a (.virt 17210) := by
  have c9588 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9589 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9590 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_16
  simp only [← c9588, ← c9589, k3, ← c9590] at e_138_16
  have hr := e_138_16
  linear_combination hr

theorem publicBatchWrapper86_f2341 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 19) = a (.wire 75 59) * a (.wire 138 67) := by
  have c9591 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9592 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9593 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_4
  simp only [← c9591, ← c9592, ← c9593] at e_139_4
  have hr := e_139_4
  linear_combination hr

theorem publicBatchWrapper86_f2342 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 19) = a (.virt 200) := by
  have c9594 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9594

theorem publicBatchWrapper86_f2343 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 71) = a (.virt 14808) - a (.virt 17211) := by
  have c9595 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9596 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9597 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_17
  simp only [← c9595, ← c9596, k3, ← c9597] at e_138_17
  have hr := e_138_17
  linear_combination hr

theorem publicBatchWrapper86_f2344 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 23) = a (.wire 75 59) * a (.wire 138 71) := by
  have c9598 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9599 := (publicBatchWrapper86_copies299 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9600 := (publicBatchWrapper86_copies300 a h).1
  have e_139_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_5
  simp only [← c9598, ← c9599, ← c9600] at e_139_5
  have hr := e_139_5
  linear_combination hr

theorem publicBatchWrapper86_f2345 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 23) = a (.virt 200) := by
  have c9601 := (publicBatchWrapper86_copies300 a h).2.1
  exact c9601

theorem publicBatchWrapper86_f2346 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 75) = a (.virt 14809) - a (.virt 17212) := by
  have c9602 := (publicBatchWrapper86_copies300 a h).2.2.1
  have c9603 := (publicBatchWrapper86_copies300 a h).2.2.2.1
  have c9604 := (publicBatchWrapper86_copies300 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_18
  simp only [← c9602, ← c9603, k3, ← c9604] at e_138_18
  have hr := e_138_18
  linear_combination hr

theorem publicBatchWrapper86_f2347 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 27) = a (.wire 75 59) * a (.wire 138 75) := by
  have c9605 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.1
  have c9606 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.1
  have c9607 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.1
  have e_139_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_6
  simp only [← c9605, ← c9606, ← c9607] at e_139_6
  have hr := e_139_6
  linear_combination hr

theorem publicBatchWrapper86_f2348 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 27) = a (.virt 200) := by
  have c9608 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.1
  exact c9608

theorem publicBatchWrapper86_f2349 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 138 79) = a (.virt 15003) - a (.virt 17206) := by
  have c9609 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.1
  have c9610 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9611 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_138_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row138 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_138_19
  simp only [← c9609, ← c9610, k3, ← c9611] at e_138_19
  have hr := e_138_19
  linear_combination hr

theorem publicBatchWrapper86_f2350 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 31) = a (.wire 77 15) * a (.wire 138 79) := by
  have c9612 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9613 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9614 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_7
  simp only [← c9612, ← c9613, ← c9614] at e_139_7
  have hr := e_139_7
  linear_combination hr

theorem publicBatchWrapper86_f2351 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 31) = a (.virt 200) := by
  have c9615 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9615

theorem publicBatchWrapper86_f2352 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 3) = a (.virt 15004) - a (.virt 17207) := by
  have c9616 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9617 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9618 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_0
  simp only [← c9616, ← c9617, k3, ← c9618] at e_140_0
  have hr := e_140_0
  linear_combination hr

theorem publicBatchWrapper86_f2353 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 35) = a (.wire 77 15) * a (.wire 140 3) := by
  have c9619 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9620 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9621 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_8
  simp only [← c9619, ← c9620, ← c9621] at e_139_8
  have hr := e_139_8
  linear_combination hr

theorem publicBatchWrapper86_f2354 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 35) = a (.virt 200) := by
  have c9622 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9622

theorem publicBatchWrapper86_f2355 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 7) = a (.virt 15005) - a (.virt 17208) := by
  have c9623 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9624 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9625 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_1
  simp only [← c9623, ← c9624, k3, ← c9625] at e_140_1
  have hr := e_140_1
  linear_combination hr

theorem publicBatchWrapper86_f2356 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 39) = a (.wire 77 15) * a (.wire 140 7) := by
  have c9626 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9627 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9628 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_9
  simp only [← c9626, ← c9627, ← c9628] at e_139_9
  have hr := e_139_9
  linear_combination hr

theorem publicBatchWrapper86_f2357 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 39) = a (.virt 200) := by
  have c9629 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9629

theorem publicBatchWrapper86_f2358 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 11) = a (.virt 15006) - a (.virt 17209) := by
  have c9630 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9631 := (publicBatchWrapper86_copies300 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9632 := (publicBatchWrapper86_copies301 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_2
  simp only [← c9630, ← c9631, k3, ← c9632] at e_140_2
  have hr := e_140_2
  linear_combination hr

theorem publicBatchWrapper86_f2359 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 43) = a (.wire 77 15) * a (.wire 140 11) := by
  have c9633 := (publicBatchWrapper86_copies301 a h).2.1
  have c9634 := (publicBatchWrapper86_copies301 a h).2.2.1
  have c9635 := (publicBatchWrapper86_copies301 a h).2.2.2.1
  have e_139_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_10
  simp only [← c9633, ← c9634, ← c9635] at e_139_10
  have hr := e_139_10
  linear_combination hr

theorem publicBatchWrapper86_f2360 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 43) = a (.virt 200) := by
  have c9636 := (publicBatchWrapper86_copies301 a h).2.2.2.2.1
  exact c9636

theorem publicBatchWrapper86_f2361 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 15) = a (.virt 15007) - a (.virt 17210) := by
  have c9637 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.1
  have c9638 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.1
  have c9639 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_3
  simp only [← c9637, ← c9638, k3, ← c9639] at e_140_3
  have hr := e_140_3
  linear_combination hr

theorem publicBatchWrapper86_f2362 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 47) = a (.wire 77 15) * a (.wire 140 15) := by
  have c9640 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.1
  have c9641 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.1
  have c9642 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_139_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_11
  simp only [← c9640, ← c9641, ← c9642] at e_139_11
  have hr := e_139_11
  linear_combination hr

theorem publicBatchWrapper86_f2363 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 47) = a (.virt 200) := by
  have c9643 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c9643

theorem publicBatchWrapper86_f2364 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 19) = a (.virt 15008) - a (.virt 17211) := by
  have c9644 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9645 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9646 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_4
  simp only [← c9644, ← c9645, k3, ← c9646] at e_140_4
  have hr := e_140_4
  linear_combination hr

theorem publicBatchWrapper86_f2365 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 51) = a (.wire 77 15) * a (.wire 140 19) := by
  have c9647 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9648 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9649 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_12
  simp only [← c9647, ← c9648, ← c9649] at e_139_12
  have hr := e_139_12
  linear_combination hr

theorem publicBatchWrapper86_f2366 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 51) = a (.virt 200) := by
  have c9650 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9650

theorem publicBatchWrapper86_f2367 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 23) = a (.virt 15009) - a (.virt 17212) := by
  have c9651 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9652 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9653 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_5
  simp only [← c9651, ← c9652, k3, ← c9653] at e_140_5
  have hr := e_140_5
  linear_combination hr

theorem publicBatchWrapper86_f2368 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 55) = a (.wire 77 15) * a (.wire 140 23) := by
  have c9654 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9655 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9656 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_13
  simp only [← c9654, ← c9655, ← c9656] at e_139_13
  have hr := e_139_13
  linear_combination hr

theorem publicBatchWrapper86_f2369 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 55) = a (.virt 200) := by
  have c9657 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9657

theorem publicBatchWrapper86_f2370 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 27) = a (.virt 15203) - a (.virt 17206) := by
  have c9658 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9659 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9660 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_6
  simp only [← c9658, ← c9659, k3, ← c9660] at e_140_6
  have hr := e_140_6
  linear_combination hr

theorem publicBatchWrapper86_f2371 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 59) = a (.wire 77 51) * a (.wire 140 27) := by
  have c9661 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9662 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9663 := (publicBatchWrapper86_copies301 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_139_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_14
  simp only [← c9661, ← c9662, ← c9663] at e_139_14
  have hr := e_139_14
  linear_combination hr

theorem publicBatchWrapper86_f2372 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 59) = a (.virt 200) := by
  have c9664 := (publicBatchWrapper86_copies302 a h).1
  exact c9664

theorem publicBatchWrapper86_f2373 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 31) = a (.virt 15204) - a (.virt 17207) := by
  have c9665 := (publicBatchWrapper86_copies302 a h).2.1
  have c9666 := (publicBatchWrapper86_copies302 a h).2.2.1
  have c9667 := (publicBatchWrapper86_copies302 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_7
  simp only [← c9665, ← c9666, k3, ← c9667] at e_140_7
  have hr := e_140_7
  linear_combination hr

theorem publicBatchWrapper86_f2374 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 63) = a (.wire 77 51) * a (.wire 140 31) := by
  have c9668 := (publicBatchWrapper86_copies302 a h).2.2.2.2.1
  have c9669 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.1
  have c9670 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.1
  have e_139_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_15
  simp only [← c9668, ← c9669, ← c9670] at e_139_15
  have hr := e_139_15
  linear_combination hr

theorem publicBatchWrapper86_f2375 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 63) = a (.virt 200) := by
  have c9671 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.1
  exact c9671

theorem publicBatchWrapper86_f2376 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 35) = a (.virt 15205) - a (.virt 17208) := by
  have c9672 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.1
  have c9673 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.1
  have c9674 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_8
  simp only [← c9672, ← c9673, k3, ← c9674] at e_140_8
  have hr := e_140_8
  linear_combination hr

theorem publicBatchWrapper86_f2377 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 67) = a (.wire 77 51) * a (.wire 140 35) := by
  have c9675 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9676 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9677 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_16
  simp only [← c9675, ← c9676, ← c9677] at e_139_16
  have hr := e_139_16
  linear_combination hr

theorem publicBatchWrapper86_f2378 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 67) = a (.virt 200) := by
  have c9678 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9678

theorem publicBatchWrapper86_f2379 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 39) = a (.virt 15206) - a (.virt 17209) := by
  have c9679 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9680 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9681 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_9
  simp only [← c9679, ← c9680, k3, ← c9681] at e_140_9
  have hr := e_140_9
  linear_combination hr

theorem publicBatchWrapper86_f2380 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 71) = a (.wire 77 51) * a (.wire 140 39) := by
  have c9682 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9683 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9684 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_17
  simp only [← c9682, ← c9683, ← c9684] at e_139_17
  have hr := e_139_17
  linear_combination hr

theorem publicBatchWrapper86_f2381 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 71) = a (.virt 200) := by
  have c9685 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9685

theorem publicBatchWrapper86_f2382 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 43) = a (.virt 15207) - a (.virt 17210) := by
  have c9686 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9687 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9688 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_10
  simp only [← c9686, ← c9687, k3, ← c9688] at e_140_10
  have hr := e_140_10
  linear_combination hr

theorem publicBatchWrapper86_f2383 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 75) = a (.wire 77 51) * a (.wire 140 43) := by
  have c9689 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9690 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9691 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_139_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_18
  simp only [← c9689, ← c9690, ← c9691] at e_139_18
  have hr := e_139_18
  linear_combination hr

theorem publicBatchWrapper86_f2384 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 75) = a (.virt 200) := by
  have c9692 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9692

theorem publicBatchWrapper86_f2385 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 47) = a (.virt 15208) - a (.virt 17211) := by
  have c9693 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9694 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9695 := (publicBatchWrapper86_copies302 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_11
  simp only [← c9693, ← c9694, k3, ← c9695] at e_140_11
  have hr := e_140_11
  linear_combination hr

theorem publicBatchWrapper86_f2386 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 79) = a (.wire 77 51) * a (.wire 140 47) := by
  have c9696 := (publicBatchWrapper86_copies303 a h).1
  have c9697 := (publicBatchWrapper86_copies303 a h).2.1
  have c9698 := (publicBatchWrapper86_copies303 a h).2.2.1
  have e_139_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row139 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_139_19
  simp only [← c9696, ← c9697, ← c9698] at e_139_19
  have hr := e_139_19
  linear_combination hr

theorem publicBatchWrapper86_f2387 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 139 79) = a (.virt 200) := by
  have c9699 := (publicBatchWrapper86_copies303 a h).2.2.2.1
  exact c9699

theorem publicBatchWrapper86_f2388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 51) = a (.virt 15209) - a (.virt 17212) := by
  have c9700 := (publicBatchWrapper86_copies303 a h).2.2.2.2.1
  have c9701 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.1
  have c9702 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_12
  simp only [← c9700, ← c9701, k3, ← c9702] at e_140_12
  have hr := e_140_12
  linear_combination hr

theorem publicBatchWrapper86_f2389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 3) = a (.wire 77 51) * a (.wire 140 51) := by
  have c9703 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.1
  have c9704 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.1
  have c9705 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.1
  have e_141_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_0
  simp only [← c9703, ← c9704, ← c9705] at e_141_0
  have hr := e_141_0
  linear_combination hr

theorem publicBatchWrapper86_f2390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 3) = a (.virt 200) := by
  have c9706 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c9706

theorem publicBatchWrapper86_f2391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 55) = a (.virt 15403) - a (.virt 17206) := by
  have c9707 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9708 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9709 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_13
  simp only [← c9707, ← c9708, k3, ← c9709] at e_140_13
  have hr := e_140_13
  linear_combination hr

theorem publicBatchWrapper86_f2392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 7) = a (.wire 79 7) * a (.wire 140 55) := by
  have c9710 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9711 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9712 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_1
  simp only [← c9710, ← c9711, ← c9712] at e_141_1
  have hr := e_141_1
  linear_combination hr

theorem publicBatchWrapper86_f2393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 7) = a (.virt 200) := by
  have c9713 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9713

theorem publicBatchWrapper86_f2394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 59) = a (.virt 15404) - a (.virt 17207) := by
  have c9714 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9715 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9716 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_14
  simp only [← c9714, ← c9715, k3, ← c9716] at e_140_14
  have hr := e_140_14
  linear_combination hr

theorem publicBatchWrapper86_f2395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 11) = a (.wire 79 7) * a (.wire 140 59) := by
  have c9717 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9718 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9719 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_2
  simp only [← c9717, ← c9718, ← c9719] at e_141_2
  have hr := e_141_2
  linear_combination hr

theorem publicBatchWrapper86_f2396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 11) = a (.virt 200) := by
  have c9720 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9720

theorem publicBatchWrapper86_f2397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 63) = a (.virt 15405) - a (.virt 17208) := by
  have c9721 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9722 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9723 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_15
  simp only [← c9721, ← c9722, k3, ← c9723] at e_140_15
  have hr := e_140_15
  linear_combination hr

theorem publicBatchWrapper86_f2398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 15) = a (.wire 79 7) * a (.wire 140 63) := by
  have c9724 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9725 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9726 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_3
  simp only [← c9724, ← c9725, ← c9726] at e_141_3
  have hr := e_141_3
  linear_combination hr

theorem publicBatchWrapper86_f2399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 15) = a (.virt 200) := by
  have c9727 := (publicBatchWrapper86_copies303 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c9727

theorem publicBatchWrapper86_f2400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 67) = a (.virt 15406) - a (.virt 17209) := by
  have c9728 := (publicBatchWrapper86_copies304 a h).1
  have c9729 := (publicBatchWrapper86_copies304 a h).2.1
  have c9730 := (publicBatchWrapper86_copies304 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_16
  simp only [← c9728, ← c9729, k3, ← c9730] at e_140_16
  have hr := e_140_16
  linear_combination hr

theorem publicBatchWrapper86_f2401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 19) = a (.wire 79 7) * a (.wire 140 67) := by
  have c9731 := (publicBatchWrapper86_copies304 a h).2.2.2.1
  have c9732 := (publicBatchWrapper86_copies304 a h).2.2.2.2.1
  have c9733 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.1
  have e_141_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_4
  simp only [← c9731, ← c9732, ← c9733] at e_141_4
  have hr := e_141_4
  linear_combination hr

theorem publicBatchWrapper86_f2402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 19) = a (.virt 200) := by
  have c9734 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.1
  exact c9734

theorem publicBatchWrapper86_f2403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 71) = a (.virt 15407) - a (.virt 17210) := by
  have c9735 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.1
  have c9736 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.1
  have c9737 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_17
  simp only [← c9735, ← c9736, k3, ← c9737] at e_140_17
  have hr := e_140_17
  linear_combination hr

theorem publicBatchWrapper86_f2404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 23) = a (.wire 79 7) * a (.wire 140 71) := by
  have c9738 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9739 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9740 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_5
  simp only [← c9738, ← c9739, ← c9740] at e_141_5
  have hr := e_141_5
  linear_combination hr

theorem publicBatchWrapper86_f2405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 23) = a (.virt 200) := by
  have c9741 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9741

theorem publicBatchWrapper86_f2406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 75) = a (.virt 15408) - a (.virt 17211) := by
  have c9742 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9743 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9744 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_18
  simp only [← c9742, ← c9743, k3, ← c9744] at e_140_18
  have hr := e_140_18
  linear_combination hr

theorem publicBatchWrapper86_f2407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 27) = a (.wire 79 7) * a (.wire 140 75) := by
  have c9745 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9746 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9747 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_6
  simp only [← c9745, ← c9746, ← c9747] at e_141_6
  have hr := e_141_6
  linear_combination hr

theorem publicBatchWrapper86_f2408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 27) = a (.virt 200) := by
  have c9748 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9748

theorem publicBatchWrapper86_f2409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 140 79) = a (.virt 15409) - a (.virt 17212) := by
  have c9749 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9750 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9751 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_140_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row140 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_140_19
  simp only [← c9749, ← c9750, k3, ← c9751] at e_140_19
  have hr := e_140_19
  linear_combination hr

theorem publicBatchWrapper86_f2410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 31) = a (.wire 79 7) * a (.wire 140 79) := by
  have c9752 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9753 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9754 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_7
  simp only [← c9752, ← c9753, ← c9754] at e_141_7
  have hr := e_141_7
  linear_combination hr

theorem publicBatchWrapper86_f2411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 31) = a (.virt 200) := by
  have c9755 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9755

theorem publicBatchWrapper86_f2412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 3) = a (.virt 15603) - a (.virt 17206) := by
  have c9756 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9757 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9758 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_0
  simp only [← c9756, ← c9757, k3, ← c9758] at e_142_0
  have hr := e_142_0
  linear_combination hr

theorem publicBatchWrapper86_f2413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 35) = a (.wire 79 43) * a (.wire 142 3) := by
  have c9759 := (publicBatchWrapper86_copies304 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9760 := (publicBatchWrapper86_copies305 a h).1
  have c9761 := (publicBatchWrapper86_copies305 a h).2.1
  have e_141_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_8
  simp only [← c9759, ← c9760, ← c9761] at e_141_8
  have hr := e_141_8
  linear_combination hr

theorem publicBatchWrapper86_f2414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 35) = a (.virt 200) := by
  have c9762 := (publicBatchWrapper86_copies305 a h).2.2.1
  exact c9762

theorem publicBatchWrapper86_f2415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 7) = a (.virt 15604) - a (.virt 17207) := by
  have c9763 := (publicBatchWrapper86_copies305 a h).2.2.2.1
  have c9764 := (publicBatchWrapper86_copies305 a h).2.2.2.2.1
  have c9765 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_1
  simp only [← c9763, ← c9764, k3, ← c9765] at e_142_1
  have hr := e_142_1
  linear_combination hr

theorem publicBatchWrapper86_f2416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 39) = a (.wire 79 43) * a (.wire 142 7) := by
  have c9766 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.1
  have c9767 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.1
  have c9768 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.1
  have e_141_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_9
  simp only [← c9766, ← c9767, ← c9768] at e_141_9
  have hr := e_141_9
  linear_combination hr

theorem publicBatchWrapper86_f2417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 39) = a (.virt 200) := by
  have c9769 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.1
  exact c9769

theorem publicBatchWrapper86_f2418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 11) = a (.virt 15605) - a (.virt 17208) := by
  have c9770 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9771 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9772 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_2
  simp only [← c9770, ← c9771, k3, ← c9772] at e_142_2
  have hr := e_142_2
  linear_combination hr

theorem publicBatchWrapper86_f2419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 43) = a (.wire 79 43) * a (.wire 142 11) := by
  have c9773 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9774 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9775 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_10
  simp only [← c9773, ← c9774, ← c9775] at e_141_10
  have hr := e_141_10
  linear_combination hr

theorem publicBatchWrapper86_f2420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 43) = a (.virt 200) := by
  have c9776 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9776

theorem publicBatchWrapper86_f2421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 15) = a (.virt 15606) - a (.virt 17209) := by
  have c9777 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9778 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9779 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_3
  simp only [← c9777, ← c9778, k3, ← c9779] at e_142_3
  have hr := e_142_3
  linear_combination hr

theorem publicBatchWrapper86_f2422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 47) = a (.wire 79 43) * a (.wire 142 15) := by
  have c9780 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9781 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9782 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_11
  simp only [← c9780, ← c9781, ← c9782] at e_141_11
  have hr := e_141_11
  linear_combination hr

theorem publicBatchWrapper86_f2423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 47) = a (.virt 200) := by
  have c9783 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9783

theorem publicBatchWrapper86_f2424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 19) = a (.virt 15607) - a (.virt 17210) := by
  have c9784 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9785 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9786 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_4
  simp only [← c9784, ← c9785, k3, ← c9786] at e_142_4
  have hr := e_142_4
  linear_combination hr

theorem publicBatchWrapper86_f2425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 51) = a (.wire 79 43) * a (.wire 142 19) := by
  have c9787 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9788 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9789 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_12
  simp only [← c9787, ← c9788, ← c9789] at e_141_12
  have hr := e_141_12
  linear_combination hr

theorem publicBatchWrapper86_f2426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 51) = a (.virt 200) := by
  have c9790 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9790

theorem publicBatchWrapper86_f2427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 23) = a (.virt 15608) - a (.virt 17211) := by
  have c9791 := (publicBatchWrapper86_copies305 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9792 := (publicBatchWrapper86_copies306 a h).1
  have c9793 := (publicBatchWrapper86_copies306 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_5
  simp only [← c9791, ← c9792, k3, ← c9793] at e_142_5
  have hr := e_142_5
  linear_combination hr

theorem publicBatchWrapper86_f2428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 55) = a (.wire 79 43) * a (.wire 142 23) := by
  have c9794 := (publicBatchWrapper86_copies306 a h).2.2.1
  have c9795 := (publicBatchWrapper86_copies306 a h).2.2.2.1
  have c9796 := (publicBatchWrapper86_copies306 a h).2.2.2.2.1
  have e_141_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_13
  simp only [← c9794, ← c9795, ← c9796] at e_141_13
  have hr := e_141_13
  linear_combination hr

theorem publicBatchWrapper86_f2429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 55) = a (.virt 200) := by
  have c9797 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.1
  exact c9797

theorem publicBatchWrapper86_f2430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 27) = a (.virt 15609) - a (.virt 17212) := by
  have c9798 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.1
  have c9799 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.1
  have c9800 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_6
  simp only [← c9798, ← c9799, k3, ← c9800] at e_142_6
  have hr := e_142_6
  linear_combination hr

theorem publicBatchWrapper86_f2431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 59) = a (.wire 79 43) * a (.wire 142 27) := by
  have c9801 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.1
  have c9802 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9803 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_14
  simp only [← c9801, ← c9802, ← c9803] at e_141_14
  have hr := e_141_14
  linear_combination hr

theorem publicBatchWrapper86_f2432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 59) = a (.virt 200) := by
  have c9804 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9804

theorem publicBatchWrapper86_f2433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 31) = a (.virt 15803) - a (.virt 17206) := by
  have c9805 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9806 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9807 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_7
  simp only [← c9805, ← c9806, k3, ← c9807] at e_142_7
  have hr := e_142_7
  linear_combination hr

theorem publicBatchWrapper86_f2434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 63) = a (.wire 79 79) * a (.wire 142 31) := by
  have c9808 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9809 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9810 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_15
  simp only [← c9808, ← c9809, ← c9810] at e_141_15
  have hr := e_141_15
  linear_combination hr

theorem publicBatchWrapper86_f2435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 63) = a (.virt 200) := by
  have c9811 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9811

theorem publicBatchWrapper86_f2436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 35) = a (.virt 15804) - a (.virt 17207) := by
  have c9812 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9813 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9814 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_8
  simp only [← c9812, ← c9813, k3, ← c9814] at e_142_8
  have hr := e_142_8
  linear_combination hr

theorem publicBatchWrapper86_f2437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 67) = a (.wire 79 79) * a (.wire 142 35) := by
  have c9815 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9816 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9817 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_16
  simp only [← c9815, ← c9816, ← c9817] at e_141_16
  have hr := e_141_16
  linear_combination hr

theorem publicBatchWrapper86_f2438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 67) = a (.virt 200) := by
  have c9818 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9818

theorem publicBatchWrapper86_f2439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 39) = a (.virt 15805) - a (.virt 17208) := by
  have c9819 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9820 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9821 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_9
  simp only [← c9819, ← c9820, k3, ← c9821] at e_142_9
  have hr := e_142_9
  linear_combination hr

theorem publicBatchWrapper86_f2440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 71) = a (.wire 79 79) * a (.wire 142 39) := by
  have c9822 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9823 := (publicBatchWrapper86_copies306 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9824 := (publicBatchWrapper86_copies307 a h).1
  have e_141_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_17
  simp only [← c9822, ← c9823, ← c9824] at e_141_17
  have hr := e_141_17
  linear_combination hr

theorem publicBatchWrapper86_f2441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 71) = a (.virt 200) := by
  have c9825 := (publicBatchWrapper86_copies307 a h).2.1
  exact c9825

theorem publicBatchWrapper86_f2442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 43) = a (.virt 15806) - a (.virt 17209) := by
  have c9826 := (publicBatchWrapper86_copies307 a h).2.2.1
  have c9827 := (publicBatchWrapper86_copies307 a h).2.2.2.1
  have c9828 := (publicBatchWrapper86_copies307 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_10
  simp only [← c9826, ← c9827, k3, ← c9828] at e_142_10
  have hr := e_142_10
  linear_combination hr

theorem publicBatchWrapper86_f2443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 75) = a (.wire 79 79) * a (.wire 142 43) := by
  have c9829 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.1
  have c9830 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.1
  have c9831 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.1
  have e_141_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_18
  simp only [← c9829, ← c9830, ← c9831] at e_141_18
  have hr := e_141_18
  linear_combination hr

theorem publicBatchWrapper86_f2444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 75) = a (.virt 200) := by
  have c9832 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.1
  exact c9832

theorem publicBatchWrapper86_f2445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 47) = a (.virt 15807) - a (.virt 17210) := by
  have c9833 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.1
  have c9834 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9835 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_11
  simp only [← c9833, ← c9834, k3, ← c9835] at e_142_11
  have hr := e_142_11
  linear_combination hr

theorem publicBatchWrapper86_f2446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 79) = a (.wire 79 79) * a (.wire 142 47) := by
  have c9836 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9837 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9838 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_141_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row141 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_141_19
  simp only [← c9836, ← c9837, ← c9838] at e_141_19
  have hr := e_141_19
  linear_combination hr

theorem publicBatchWrapper86_f2447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 141 79) = a (.virt 200) := by
  have c9839 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9839

theorem publicBatchWrapper86_f2448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 51) = a (.virt 15808) - a (.virt 17211) := by
  have c9840 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9841 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9842 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_12
  simp only [← c9840, ← c9841, k3, ← c9842] at e_142_12
  have hr := e_142_12
  linear_combination hr

theorem publicBatchWrapper86_f2449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 3) = a (.wire 79 79) * a (.wire 142 51) := by
  have c9843 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9844 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9845 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_0
  simp only [← c9843, ← c9844, ← c9845] at e_143_0
  have hr := e_143_0
  linear_combination hr

theorem publicBatchWrapper86_f2450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 3) = a (.virt 200) := by
  have c9846 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9846

theorem publicBatchWrapper86_f2451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 55) = a (.virt 15809) - a (.virt 17212) := by
  have c9847 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9848 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9849 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_13
  simp only [← c9847, ← c9848, k3, ← c9849] at e_142_13
  have hr := e_142_13
  linear_combination hr

theorem publicBatchWrapper86_f2452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 7) = a (.wire 79 79) * a (.wire 142 55) := by
  have c9850 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9851 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9852 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_1
  simp only [← c9850, ← c9851, ← c9852] at e_143_1
  have hr := e_143_1
  linear_combination hr

theorem publicBatchWrapper86_f2453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 7) = a (.virt 200) := by
  have c9853 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9853

theorem publicBatchWrapper86_f2454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 59) = a (.virt 16003) - a (.virt 17206) := by
  have c9854 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9855 := (publicBatchWrapper86_copies307 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9856 := (publicBatchWrapper86_copies308 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_14
  simp only [← c9854, ← c9855, k3, ← c9856] at e_142_14
  have hr := e_142_14
  linear_combination hr

theorem publicBatchWrapper86_f2455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 11) = a (.wire 81 35) * a (.wire 142 59) := by
  have c9857 := (publicBatchWrapper86_copies308 a h).2.1
  have c9858 := (publicBatchWrapper86_copies308 a h).2.2.1
  have c9859 := (publicBatchWrapper86_copies308 a h).2.2.2.1
  have e_143_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_2
  simp only [← c9857, ← c9858, ← c9859] at e_143_2
  have hr := e_143_2
  linear_combination hr

theorem publicBatchWrapper86_f2456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 11) = a (.virt 200) := by
  have c9860 := (publicBatchWrapper86_copies308 a h).2.2.2.2.1
  exact c9860

theorem publicBatchWrapper86_f2457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 63) = a (.virt 16004) - a (.virt 17207) := by
  have c9861 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.1
  have c9862 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.1
  have c9863 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_15
  simp only [← c9861, ← c9862, k3, ← c9863] at e_142_15
  have hr := e_142_15
  linear_combination hr

theorem publicBatchWrapper86_f2458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 15) = a (.wire 81 35) * a (.wire 142 63) := by
  have c9864 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.1
  have c9865 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.1
  have c9866 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_143_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_3
  simp only [← c9864, ← c9865, ← c9866] at e_143_3
  have hr := e_143_3
  linear_combination hr

theorem publicBatchWrapper86_f2459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 15) = a (.virt 200) := by
  have c9867 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c9867

theorem publicBatchWrapper86_f2460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 67) = a (.virt 16005) - a (.virt 17208) := by
  have c9868 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9869 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9870 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_16
  simp only [← c9868, ← c9869, k3, ← c9870] at e_142_16
  have hr := e_142_16
  linear_combination hr

theorem publicBatchWrapper86_f2461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 19) = a (.wire 81 35) * a (.wire 142 67) := by
  have c9871 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9872 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9873 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_4
  simp only [← c9871, ← c9872, ← c9873] at e_143_4
  have hr := e_143_4
  linear_combination hr

theorem publicBatchWrapper86_f2462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 19) = a (.virt 200) := by
  have c9874 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9874

theorem publicBatchWrapper86_f2463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 71) = a (.virt 16006) - a (.virt 17209) := by
  have c9875 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9876 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9877 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_17
  simp only [← c9875, ← c9876, k3, ← c9877] at e_142_17
  have hr := e_142_17
  linear_combination hr

theorem publicBatchWrapper86_f2464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 23) = a (.wire 81 35) * a (.wire 142 71) := by
  have c9878 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9879 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9880 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_5
  simp only [← c9878, ← c9879, ← c9880] at e_143_5
  have hr := e_143_5
  linear_combination hr

theorem publicBatchWrapper86_f2465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 23) = a (.virt 200) := by
  have c9881 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9881

theorem publicBatchWrapper86_f2466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 75) = a (.virt 16007) - a (.virt 17210) := by
  have c9882 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9883 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9884 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_18
  simp only [← c9882, ← c9883, k3, ← c9884] at e_142_18
  have hr := e_142_18
  linear_combination hr

theorem publicBatchWrapper86_f2467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 27) = a (.wire 81 35) * a (.wire 142 75) := by
  have c9885 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9886 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9887 := (publicBatchWrapper86_copies308 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_143_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_6
  simp only [← c9885, ← c9886, ← c9887] at e_143_6
  have hr := e_143_6
  linear_combination hr

theorem publicBatchWrapper86_f2468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 27) = a (.virt 200) := by
  have c9888 := (publicBatchWrapper86_copies309 a h).1
  exact c9888

theorem publicBatchWrapper86_f2469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 142 79) = a (.virt 16008) - a (.virt 17211) := by
  have c9889 := (publicBatchWrapper86_copies309 a h).2.1
  have c9890 := (publicBatchWrapper86_copies309 a h).2.2.1
  have c9891 := (publicBatchWrapper86_copies309 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_142_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row142 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_142_19
  simp only [← c9889, ← c9890, k3, ← c9891] at e_142_19
  have hr := e_142_19
  linear_combination hr

theorem publicBatchWrapper86_f2470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 31) = a (.wire 81 35) * a (.wire 142 79) := by
  have c9892 := (publicBatchWrapper86_copies309 a h).2.2.2.2.1
  have c9893 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.1
  have c9894 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.1
  have e_143_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_7
  simp only [← c9892, ← c9893, ← c9894] at e_143_7
  have hr := e_143_7
  linear_combination hr

theorem publicBatchWrapper86_f2471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 31) = a (.virt 200) := by
  have c9895 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.1
  exact c9895

theorem publicBatchWrapper86_f2472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 3) = a (.virt 16009) - a (.virt 17212) := by
  have c9896 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.1
  have c9897 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.1
  have c9898 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_0
  simp only [← c9896, ← c9897, k3, ← c9898] at e_144_0
  have hr := e_144_0
  linear_combination hr

theorem publicBatchWrapper86_f2473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 35) = a (.wire 81 35) * a (.wire 144 3) := by
  have c9899 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9900 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9901 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_8
  simp only [← c9899, ← c9900, ← c9901] at e_143_8
  have hr := e_143_8
  linear_combination hr

theorem publicBatchWrapper86_f2474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 35) = a (.virt 200) := by
  have c9902 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9902

theorem publicBatchWrapper86_f2475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 7) = a (.virt 16203) - a (.virt 17206) := by
  have c9903 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9904 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9905 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_1
  simp only [← c9903, ← c9904, k3, ← c9905] at e_144_1
  have hr := e_144_1
  linear_combination hr

theorem publicBatchWrapper86_f2476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 39) = a (.wire 81 71) * a (.wire 144 7) := by
  have c9906 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9907 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9908 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_9
  simp only [← c9906, ← c9907, ← c9908] at e_143_9
  have hr := e_143_9
  linear_combination hr

theorem publicBatchWrapper86_f2477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 39) = a (.virt 200) := by
  have c9909 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9909

theorem publicBatchWrapper86_f2478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 11) = a (.virt 16204) - a (.virt 17207) := by
  have c9910 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9911 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9912 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_2
  simp only [← c9910, ← c9911, k3, ← c9912] at e_144_2
  have hr := e_144_2
  linear_combination hr

theorem publicBatchWrapper86_f2479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 43) = a (.wire 81 71) * a (.wire 144 11) := by
  have c9913 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9914 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9915 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_10
  simp only [← c9913, ← c9914, ← c9915] at e_143_10
  have hr := e_143_10
  linear_combination hr

theorem publicBatchWrapper86_f2480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 43) = a (.virt 200) := by
  have c9916 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9916

theorem publicBatchWrapper86_f2481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 15) = a (.virt 16205) - a (.virt 17208) := by
  have c9917 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9918 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9919 := (publicBatchWrapper86_copies309 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_3
  simp only [← c9917, ← c9918, k3, ← c9919] at e_144_3
  have hr := e_144_3
  linear_combination hr

theorem publicBatchWrapper86_f2482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 47) = a (.wire 81 71) * a (.wire 144 15) := by
  have c9920 := (publicBatchWrapper86_copies310 a h).1
  have c9921 := (publicBatchWrapper86_copies310 a h).2.1
  have c9922 := (publicBatchWrapper86_copies310 a h).2.2.1
  have e_143_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_11
  simp only [← c9920, ← c9921, ← c9922] at e_143_11
  have hr := e_143_11
  linear_combination hr

theorem publicBatchWrapper86_f2483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 47) = a (.virt 200) := by
  have c9923 := (publicBatchWrapper86_copies310 a h).2.2.2.1
  exact c9923

theorem publicBatchWrapper86_f2484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 19) = a (.virt 16206) - a (.virt 17209) := by
  have c9924 := (publicBatchWrapper86_copies310 a h).2.2.2.2.1
  have c9925 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.1
  have c9926 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_4
  simp only [← c9924, ← c9925, k3, ← c9926] at e_144_4
  have hr := e_144_4
  linear_combination hr

theorem publicBatchWrapper86_f2485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 51) = a (.wire 81 71) * a (.wire 144 19) := by
  have c9927 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.1
  have c9928 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.1
  have c9929 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.1
  have e_143_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_12
  simp only [← c9927, ← c9928, ← c9929] at e_143_12
  have hr := e_143_12
  linear_combination hr

theorem publicBatchWrapper86_f2486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 51) = a (.virt 200) := by
  have c9930 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c9930

theorem publicBatchWrapper86_f2487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 23) = a (.virt 16207) - a (.virt 17210) := by
  have c9931 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9932 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9933 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_5
  simp only [← c9931, ← c9932, k3, ← c9933] at e_144_5
  have hr := e_144_5
  linear_combination hr

theorem publicBatchWrapper86_f2488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 55) = a (.wire 81 71) * a (.wire 144 23) := by
  have c9934 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9935 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9936 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_13
  simp only [← c9934, ← c9935, ← c9936] at e_143_13
  have hr := e_143_13
  linear_combination hr

theorem publicBatchWrapper86_f2489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 55) = a (.virt 200) := by
  have c9937 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9937

theorem publicBatchWrapper86_f2490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 27) = a (.virt 16208) - a (.virt 17211) := by
  have c9938 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9939 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9940 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_6
  simp only [← c9938, ← c9939, k3, ← c9940] at e_144_6
  have hr := e_144_6
  linear_combination hr

theorem publicBatchWrapper86_f2491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 59) = a (.wire 81 71) * a (.wire 144 27) := by
  have c9941 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9942 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9943 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_14
  simp only [← c9941, ← c9942, ← c9943] at e_143_14
  have hr := e_143_14
  linear_combination hr

theorem publicBatchWrapper86_f2492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 59) = a (.virt 200) := by
  have c9944 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9944

theorem publicBatchWrapper86_f2493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 31) = a (.virt 16209) - a (.virt 17212) := by
  have c9945 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9946 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9947 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_7
  simp only [← c9945, ← c9946, k3, ← c9947] at e_144_7
  have hr := e_144_7
  linear_combination hr

theorem publicBatchWrapper86_f2494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 63) = a (.wire 81 71) * a (.wire 144 31) := by
  have c9948 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9949 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9950 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_15
  simp only [← c9948, ← c9949, ← c9950] at e_143_15
  have hr := e_143_15
  linear_combination hr

theorem publicBatchWrapper86_f2495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 63) = a (.virt 200) := by
  have c9951 := (publicBatchWrapper86_copies310 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  exact c9951

theorem publicBatchWrapper86_f2496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 35) = a (.virt 16403) - a (.virt 17206) := by
  have c9952 := (publicBatchWrapper86_copies311 a h).1
  have c9953 := (publicBatchWrapper86_copies311 a h).2.1
  have c9954 := (publicBatchWrapper86_copies311 a h).2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_8
  simp only [← c9952, ← c9953, k3, ← c9954] at e_144_8
  have hr := e_144_8
  linear_combination hr

theorem publicBatchWrapper86_f2497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 67) = a (.wire 83 27) * a (.wire 144 35) := by
  have c9955 := (publicBatchWrapper86_copies311 a h).2.2.2.1
  have c9956 := (publicBatchWrapper86_copies311 a h).2.2.2.2.1
  have c9957 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.1
  have e_143_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_16
  simp only [← c9955, ← c9956, ← c9957] at e_143_16
  have hr := e_143_16
  linear_combination hr

theorem publicBatchWrapper86_f2498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 67) = a (.virt 200) := by
  have c9958 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.1
  exact c9958

theorem publicBatchWrapper86_f2499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 39) = a (.virt 16404) - a (.virt 17207) := by
  have c9959 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.1
  have c9960 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.1
  have c9961 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_9
  simp only [← c9959, ← c9960, k3, ← c9961] at e_144_9
  have hr := e_144_9
  linear_combination hr

theorem publicBatchWrapper86_f2500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 71) = a (.wire 83 27) * a (.wire 144 39) := by
  have c9962 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9963 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9964 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_17
  simp only [← c9962, ← c9963, ← c9964] at e_143_17
  have hr := e_143_17
  linear_combination hr

theorem publicBatchWrapper86_f2501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 71) = a (.virt 200) := by
  have c9965 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9965

theorem publicBatchWrapper86_f2502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 43) = a (.virt 16405) - a (.virt 17208) := by
  have c9966 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9967 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9968 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_10
  simp only [← c9966, ← c9967, k3, ← c9968] at e_144_10
  have hr := e_144_10
  linear_combination hr

theorem publicBatchWrapper86_f2503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 75) = a (.wire 83 27) * a (.wire 144 43) := by
  have c9969 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9970 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9971 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_18
  simp only [← c9969, ← c9970, ← c9971] at e_143_18
  have hr := e_143_18
  linear_combination hr

theorem publicBatchWrapper86_f2504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 75) = a (.virt 200) := by
  have c9972 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9972

theorem publicBatchWrapper86_f2505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 47) = a (.virt 16406) - a (.virt 17209) := by
  have c9973 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9974 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9975 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_11
  simp only [← c9973, ← c9974, k3, ← c9975] at e_144_11
  have hr := e_144_11
  linear_combination hr

theorem publicBatchWrapper86_f2506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 79) = a (.wire 83 27) * a (.wire 144 47) := by
  have c9976 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9977 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9978 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_143_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row143 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_143_19
  simp only [← c9976, ← c9977, ← c9978] at e_143_19
  have hr := e_143_19
  linear_combination hr

theorem publicBatchWrapper86_f2507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 143 79) = a (.virt 200) := by
  have c9979 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c9979

theorem publicBatchWrapper86_f2508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 51) = a (.virt 16407) - a (.virt 17210) := by
  have c9980 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9981 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9982 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_12
  simp only [← c9980, ← c9981, k3, ← c9982] at e_144_12
  have hr := e_144_12
  linear_combination hr

theorem publicBatchWrapper86_f2509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 3) = a (.wire 83 27) * a (.wire 144 51) := by
  have c9983 := (publicBatchWrapper86_copies311 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c9984 := (publicBatchWrapper86_copies312 a h).1
  have c9985 := (publicBatchWrapper86_copies312 a h).2.1
  have e_145_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_0
  simp only [← c9983, ← c9984, ← c9985] at e_145_0
  have hr := e_145_0
  linear_combination hr

theorem publicBatchWrapper86_f2510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 3) = a (.virt 200) := by
  have c9986 := (publicBatchWrapper86_copies312 a h).2.2.1
  exact c9986

theorem publicBatchWrapper86_f2511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 55) = a (.virt 16408) - a (.virt 17211) := by
  have c9987 := (publicBatchWrapper86_copies312 a h).2.2.2.1
  have c9988 := (publicBatchWrapper86_copies312 a h).2.2.2.2.1
  have c9989 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_13
  simp only [← c9987, ← c9988, k3, ← c9989] at e_144_13
  have hr := e_144_13
  linear_combination hr

theorem publicBatchWrapper86_f2512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 7) = a (.wire 83 27) * a (.wire 144 55) := by
  have c9990 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.1
  have c9991 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.1
  have c9992 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.1
  have e_145_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_1
  simp only [← c9990, ← c9991, ← c9992] at e_145_1
  have hr := e_145_1
  linear_combination hr

theorem publicBatchWrapper86_f2513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 7) = a (.virt 200) := by
  have c9993 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.1
  exact c9993

theorem publicBatchWrapper86_f2514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 59) = a (.virt 16409) - a (.virt 17212) := by
  have c9994 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.1
  have c9995 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c9996 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_14
  simp only [← c9994, ← c9995, k3, ← c9996] at e_144_14
  have hr := e_144_14
  linear_combination hr

theorem publicBatchWrapper86_f2515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 11) = a (.wire 83 27) * a (.wire 144 59) := by
  have c9997 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9998 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c9999 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_2
  simp only [← c9997, ← c9998, ← c9999] at e_145_2
  have hr := e_145_2
  linear_combination hr

theorem publicBatchWrapper86_f2516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 11) = a (.virt 200) := by
  have c10000 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10000

theorem publicBatchWrapper86_f2517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 63) = a (.virt 16603) - a (.virt 17206) := by
  have c10001 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10002 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10003 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_15
  simp only [← c10001, ← c10002, k3, ← c10003] at e_144_15
  have hr := e_144_15
  linear_combination hr

theorem publicBatchWrapper86_f2518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 15) = a (.wire 83 63) * a (.wire 144 63) := by
  have c10004 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10005 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10006 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_3
  simp only [← c10004, ← c10005, ← c10006] at e_145_3
  have hr := e_145_3
  linear_combination hr

theorem publicBatchWrapper86_f2519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 15) = a (.virt 200) := by
  have c10007 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10007

theorem publicBatchWrapper86_f2520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 67) = a (.virt 16604) - a (.virt 17207) := by
  have c10008 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10009 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10010 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_16
  simp only [← c10008, ← c10009, k3, ← c10010] at e_144_16
  have hr := e_144_16
  linear_combination hr

theorem publicBatchWrapper86_f2521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 19) = a (.wire 83 63) * a (.wire 144 67) := by
  have c10011 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10012 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10013 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_4
  simp only [← c10011, ← c10012, ← c10013] at e_145_4
  have hr := e_145_4
  linear_combination hr

theorem publicBatchWrapper86_f2522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 19) = a (.virt 200) := by
  have c10014 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10014

theorem publicBatchWrapper86_f2523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 71) = a (.virt 16605) - a (.virt 17208) := by
  have c10015 := (publicBatchWrapper86_copies312 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10016 := (publicBatchWrapper86_copies313 a h).1
  have c10017 := (publicBatchWrapper86_copies313 a h).2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_17
  simp only [← c10015, ← c10016, k3, ← c10017] at e_144_17
  have hr := e_144_17
  linear_combination hr

theorem publicBatchWrapper86_f2524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 23) = a (.wire 83 63) * a (.wire 144 71) := by
  have c10018 := (publicBatchWrapper86_copies313 a h).2.2.1
  have c10019 := (publicBatchWrapper86_copies313 a h).2.2.2.1
  have c10020 := (publicBatchWrapper86_copies313 a h).2.2.2.2.1
  have e_145_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_5
  simp only [← c10018, ← c10019, ← c10020] at e_145_5
  have hr := e_145_5
  linear_combination hr

theorem publicBatchWrapper86_f2525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 23) = a (.virt 200) := by
  have c10021 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.1
  exact c10021

theorem publicBatchWrapper86_f2526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 75) = a (.virt 16606) - a (.virt 17209) := by
  have c10022 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.1
  have c10023 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.1
  have c10024 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_18
  simp only [← c10022, ← c10023, k3, ← c10024] at e_144_18
  have hr := e_144_18
  linear_combination hr

theorem publicBatchWrapper86_f2527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 27) = a (.wire 83 63) * a (.wire 144 75) := by
  have c10025 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.1
  have c10026 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10027 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_6
  simp only [← c10025, ← c10026, ← c10027] at e_145_6
  have hr := e_145_6
  linear_combination hr

theorem publicBatchWrapper86_f2528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 27) = a (.virt 200) := by
  have c10028 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10028

theorem publicBatchWrapper86_f2529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 144 79) = a (.virt 16607) - a (.virt 17210) := by
  have c10029 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10030 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10031 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_144_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row144 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_144_19
  simp only [← c10029, ← c10030, k3, ← c10031] at e_144_19
  have hr := e_144_19
  linear_combination hr

theorem publicBatchWrapper86_f2530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 31) = a (.wire 83 63) * a (.wire 144 79) := by
  have c10032 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10033 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10034 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_7
  simp only [← c10032, ← c10033, ← c10034] at e_145_7
  have hr := e_145_7
  linear_combination hr

theorem publicBatchWrapper86_f2531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 31) = a (.virt 200) := by
  have c10035 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10035

theorem publicBatchWrapper86_f2532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 3) = a (.virt 16608) - a (.virt 17211) := by
  have c10036 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10037 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10038 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_0
  simp only [← c10036, ← c10037, k3, ← c10038] at e_146_0
  have hr := e_146_0
  linear_combination hr

theorem publicBatchWrapper86_f2533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 35) = a (.wire 83 63) * a (.wire 146 3) := by
  have c10039 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10040 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10041 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_8
  simp only [← c10039, ← c10040, ← c10041] at e_145_8
  have hr := e_145_8
  linear_combination hr

theorem publicBatchWrapper86_f2534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 35) = a (.virt 200) := by
  have c10042 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10042

theorem publicBatchWrapper86_f2535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 7) = a (.virt 16609) - a (.virt 17212) := by
  have c10043 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10044 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10045 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_1
  simp only [← c10043, ← c10044, k3, ← c10045] at e_146_1
  have hr := e_146_1
  linear_combination hr

theorem publicBatchWrapper86_f2536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 39) = a (.wire 83 63) * a (.wire 146 7) := by
  have c10046 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10047 := (publicBatchWrapper86_copies313 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10048 := (publicBatchWrapper86_copies314 a h).1
  have e_145_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_9
  simp only [← c10046, ← c10047, ← c10048] at e_145_9
  have hr := e_145_9
  linear_combination hr

theorem publicBatchWrapper86_f2537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 39) = a (.virt 200) := by
  have c10049 := (publicBatchWrapper86_copies314 a h).2.1
  exact c10049

theorem publicBatchWrapper86_f2538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 11) = a (.virt 16803) - a (.virt 17206) := by
  have c10050 := (publicBatchWrapper86_copies314 a h).2.2.1
  have c10051 := (publicBatchWrapper86_copies314 a h).2.2.2.1
  have c10052 := (publicBatchWrapper86_copies314 a h).2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_2
  simp only [← c10050, ← c10051, k3, ← c10052] at e_146_2
  have hr := e_146_2
  linear_combination hr

theorem publicBatchWrapper86_f2539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 43) = a (.wire 86 19) * a (.wire 146 11) := by
  have c10053 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.1
  have c10054 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.1
  have c10055 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.1
  have e_145_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_10
  simp only [← c10053, ← c10054, ← c10055] at e_145_10
  have hr := e_145_10
  linear_combination hr

theorem publicBatchWrapper86_f2540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 43) = a (.virt 200) := by
  have c10056 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.1
  exact c10056

theorem publicBatchWrapper86_f2541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 15) = a (.virt 16804) - a (.virt 17207) := by
  have c10057 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.1
  have c10058 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10059 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_3
  simp only [← c10057, ← c10058, k3, ← c10059] at e_146_3
  have hr := e_146_3
  linear_combination hr

theorem publicBatchWrapper86_f2542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 47) = a (.wire 86 19) * a (.wire 146 15) := by
  have c10060 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10061 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10062 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_11
  simp only [← c10060, ← c10061, ← c10062] at e_145_11
  have hr := e_145_11
  linear_combination hr

theorem publicBatchWrapper86_f2543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 47) = a (.virt 200) := by
  have c10063 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10063

theorem publicBatchWrapper86_f2544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 19) = a (.virt 16805) - a (.virt 17208) := by
  have c10064 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10065 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10066 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_4
  simp only [← c10064, ← c10065, k3, ← c10066] at e_146_4
  have hr := e_146_4
  linear_combination hr

theorem publicBatchWrapper86_f2545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 51) = a (.wire 86 19) * a (.wire 146 19) := by
  have c10067 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10068 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10069 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_12
  simp only [← c10067, ← c10068, ← c10069] at e_145_12
  have hr := e_145_12
  linear_combination hr

theorem publicBatchWrapper86_f2546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 51) = a (.virt 200) := by
  have c10070 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10070

theorem publicBatchWrapper86_f2547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 23) = a (.virt 16806) - a (.virt 17209) := by
  have c10071 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10072 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10073 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_5
  simp only [← c10071, ← c10072, k3, ← c10073] at e_146_5
  have hr := e_146_5
  linear_combination hr

theorem publicBatchWrapper86_f2548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 55) = a (.wire 86 19) * a (.wire 146 23) := by
  have c10074 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10075 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10076 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_13
  simp only [← c10074, ← c10075, ← c10076] at e_145_13
  have hr := e_145_13
  linear_combination hr

theorem publicBatchWrapper86_f2549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 55) = a (.virt 200) := by
  have c10077 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10077

theorem publicBatchWrapper86_f2550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 27) = a (.virt 16807) - a (.virt 17210) := by
  have c10078 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10079 := (publicBatchWrapper86_copies314 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10080 := (publicBatchWrapper86_copies315 a h).1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_6
  simp only [← c10078, ← c10079, k3, ← c10080] at e_146_6
  have hr := e_146_6
  linear_combination hr

theorem publicBatchWrapper86_f2551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 59) = a (.wire 86 19) * a (.wire 146 27) := by
  have c10081 := (publicBatchWrapper86_copies315 a h).2.1
  have c10082 := (publicBatchWrapper86_copies315 a h).2.2.1
  have c10083 := (publicBatchWrapper86_copies315 a h).2.2.2.1
  have e_145_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_14
  simp only [← c10081, ← c10082, ← c10083] at e_145_14
  have hr := e_145_14
  linear_combination hr

theorem publicBatchWrapper86_f2552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 59) = a (.virt 200) := by
  have c10084 := (publicBatchWrapper86_copies315 a h).2.2.2.2.1
  exact c10084

theorem publicBatchWrapper86_f2553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 31) = a (.virt 16808) - a (.virt 17211) := by
  have c10085 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.1
  have c10086 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.1
  have c10087 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_7
  simp only [← c10085, ← c10086, k3, ← c10087] at e_146_7
  have hr := e_146_7
  linear_combination hr

theorem publicBatchWrapper86_f2554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 63) = a (.wire 86 19) * a (.wire 146 31) := by
  have c10088 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.1
  have c10089 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.1
  have c10090 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_145_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_15
  simp only [← c10088, ← c10089, ← c10090] at e_145_15
  have hr := e_145_15
  linear_combination hr

theorem publicBatchWrapper86_f2555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 63) = a (.virt 200) := by
  have c10091 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.1
  exact c10091

theorem publicBatchWrapper86_f2556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 35) = a (.virt 16809) - a (.virt 17212) := by
  have c10092 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10093 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10094 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_8
  simp only [← c10092, ← c10093, k3, ← c10094] at e_146_8
  have hr := e_146_8
  linear_combination hr

theorem publicBatchWrapper86_f2557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 67) = a (.wire 86 19) * a (.wire 146 35) := by
  have c10095 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10096 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10097 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_16
  simp only [← c10095, ← c10096, ← c10097] at e_145_16
  have hr := e_145_16
  linear_combination hr

theorem publicBatchWrapper86_f2558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 67) = a (.virt 200) := by
  have c10098 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10098

theorem publicBatchWrapper86_f2559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 39) = a (.virt 17003) - a (.virt 17206) := by
  have c10099 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10100 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10101 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_9
  simp only [← c10099, ← c10100, k3, ← c10101] at e_146_9
  have hr := e_146_9
  linear_combination hr

theorem publicBatchWrapper86_f2560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 71) = a (.wire 86 55) * a (.wire 146 39) := by
  have c10102 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10103 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10104 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_145_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_17
  simp only [← c10102, ← c10103, ← c10104] at e_145_17
  have hr := e_145_17
  linear_combination hr

theorem publicBatchWrapper86_f2561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 71) = a (.virt 200) := by
  have c10105 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10105

theorem publicBatchWrapper86_f2562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 43) = a (.virt 17004) - a (.virt 17207) := by
  have c10106 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10107 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10108 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_10
  simp only [← c10106, ← c10107, k3, ← c10108] at e_146_10
  have hr := e_146_10
  linear_combination hr

theorem publicBatchWrapper86_f2563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 75) = a (.wire 86 55) * a (.wire 146 43) := by
  have c10109 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10110 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10111 := (publicBatchWrapper86_copies315 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_145_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_18
  simp only [← c10109, ← c10110, ← c10111] at e_145_18
  have hr := e_145_18
  linear_combination hr

theorem publicBatchWrapper86_f2564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 75) = a (.virt 200) := by
  have c10112 := (publicBatchWrapper86_copies316 a h).1
  exact c10112

theorem publicBatchWrapper86_f2565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 47) = a (.virt 17005) - a (.virt 17208) := by
  have c10113 := (publicBatchWrapper86_copies316 a h).2.1
  have c10114 := (publicBatchWrapper86_copies316 a h).2.2.1
  have c10115 := (publicBatchWrapper86_copies316 a h).2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_11
  simp only [← c10113, ← c10114, k3, ← c10115] at e_146_11
  have hr := e_146_11
  linear_combination hr

theorem publicBatchWrapper86_f2566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 79) = a (.wire 86 55) * a (.wire 146 47) := by
  have c10116 := (publicBatchWrapper86_copies316 a h).2.2.2.2.1
  have c10117 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.1
  have c10118 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.1
  have e_145_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row145 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_145_19
  simp only [← c10116, ← c10117, ← c10118] at e_145_19
  have hr := e_145_19
  linear_combination hr

theorem publicBatchWrapper86_f2567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 145 79) = a (.virt 200) := by
  have c10119 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.1
  exact c10119

theorem publicBatchWrapper86_f2568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 51) = a (.virt 17006) - a (.virt 17209) := by
  have c10120 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.1
  have c10121 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.1
  have c10122 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_12
  simp only [← c10120, ← c10121, k3, ← c10122] at e_146_12
  have hr := e_146_12
  linear_combination hr

theorem publicBatchWrapper86_f2569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 3) = a (.wire 86 55) * a (.wire 146 51) := by
  have c10123 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10124 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10125 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_0
  simp only [← c10123, ← c10124, ← c10125] at e_147_0
  have hr := e_147_0
  linear_combination hr

theorem publicBatchWrapper86_f2570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 3) = a (.virt 200) := by
  have c10126 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10126

theorem publicBatchWrapper86_f2571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 55) = a (.virt 17007) - a (.virt 17210) := by
  have c10127 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10128 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10129 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_13
  simp only [← c10127, ← c10128, k3, ← c10129] at e_146_13
  have hr := e_146_13
  linear_combination hr

theorem publicBatchWrapper86_f2572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 7) = a (.wire 86 55) * a (.wire 146 55) := by
  have c10130 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10131 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10132 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_1
  simp only [← c10130, ← c10131, ← c10132] at e_147_1
  have hr := e_147_1
  linear_combination hr

theorem publicBatchWrapper86_f2573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 7) = a (.virt 200) := by
  have c10133 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10133

theorem publicBatchWrapper86_f2574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 59) = a (.virt 17008) - a (.virt 17211) := by
  have c10134 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10135 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10136 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_14
  simp only [← c10134, ← c10135, k3, ← c10136] at e_146_14
  have hr := e_146_14
  linear_combination hr

theorem publicBatchWrapper86_f2575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 11) = a (.wire 86 55) * a (.wire 146 59) := by
  have c10137 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10138 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10139 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_2
  simp only [← c10137, ← c10138, ← c10139] at e_147_2
  have hr := e_147_2
  linear_combination hr

theorem publicBatchWrapper86_f2576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 11) = a (.virt 200) := by
  have c10140 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10140

theorem publicBatchWrapper86_f2577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 146 63) = a (.virt 17009) - a (.virt 17212) := by
  have c10141 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10142 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10143 := (publicBatchWrapper86_copies316 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  obtain ⟨k0, k1, k2, k3⟩ := publicBatchWrapper86_consts a h
  have e_146_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row146 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_146_15
  simp only [← c10141, ← c10142, k3, ← c10143] at e_146_15
  have hr := e_146_15
  linear_combination hr

theorem publicBatchWrapper86_f2578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 15) = a (.wire 86 55) * a (.wire 146 63) := by
  have c10144 := (publicBatchWrapper86_copies317 a h).1
  have c10145 := (publicBatchWrapper86_copies317 a h).2.1
  have c10146 := (publicBatchWrapper86_copies317 a h).2.2.1
  have e_147_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_3
  simp only [← c10144, ← c10145, ← c10146] at e_147_3
  have hr := e_147_3
  linear_combination hr

theorem publicBatchWrapper86_f2579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 15) = a (.virt 200) := by
  have c10147 := (publicBatchWrapper86_copies317 a h).2.2.2.1
  exact c10147

theorem publicBatchWrapper86_f2580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 19) = band (a (.wire 2 27)) (a (.wire 2 71)) := by
  have c10148 := (publicBatchWrapper86_copies317 a h).2.2.2.2.1
  have c10149 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.1
  have c10150 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.1
  have e_147_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_4
  simp only [← c10148, ← c10149, ← c10150] at e_147_4
  have hr := e_147_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 23) = band (a (.wire 147 19)) (a (.wire 4 35)) := by
  have c10151 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.1
  have c10152 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.1
  have c10153 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.1
  have e_147_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_5
  simp only [← c10151, ← c10152, ← c10153] at e_147_5
  have hr := e_147_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 27) = band (a (.wire 147 23)) (a (.wire 4 79)) := by
  have c10154 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10155 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10156 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_6
  simp only [← c10154, ← c10155, ← c10156] at e_147_6
  have hr := e_147_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 31) = band (a (.wire 147 27)) (a (.wire 5 43)) := by
  have c10157 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10158 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10159 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_7
  simp only [← c10157, ← c10158, ← c10159] at e_147_7
  have hr := e_147_7
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 35) = band (a (.wire 147 31)) (a (.wire 7 7)) := by
  have c10160 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10161 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10162 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_8
  simp only [← c10160, ← c10161, ← c10162] at e_147_8
  have hr := e_147_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 39) = band (a (.wire 147 35)) (a (.wire 7 51)) := by
  have c10163 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10164 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10165 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_9
  simp only [← c10163, ← c10164, ← c10165] at e_147_9
  have hr := e_147_9
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 43) = band (a (.wire 147 39)) (a (.wire 9 15)) := by
  have c10166 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10167 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10168 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_10
  simp only [← c10166, ← c10167, ← c10168] at e_147_10
  have hr := e_147_10
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 47) = band (a (.wire 147 43)) (a (.wire 9 59)) := by
  have c10169 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10170 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10171 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_11
  simp only [← c10169, ← c10170, ← c10171] at e_147_11
  have hr := e_147_11
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 51) = band (a (.wire 147 47)) (a (.wire 11 23)) := by
  have c10172 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10173 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10174 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_12
  simp only [← c10172, ← c10173, ← c10174] at e_147_12
  have hr := e_147_12
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 55) = band (a (.wire 147 51)) (a (.wire 11 67)) := by
  have c10175 := (publicBatchWrapper86_copies317 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10176 := (publicBatchWrapper86_copies318 a h).1
  have c10177 := (publicBatchWrapper86_copies318 a h).2.1
  have e_147_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_13
  simp only [← c10175, ← c10176, ← c10177] at e_147_13
  have hr := e_147_13
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 59) = band (a (.wire 147 55)) (a (.wire 13 31)) := by
  have c10178 := (publicBatchWrapper86_copies318 a h).2.2.1
  have c10179 := (publicBatchWrapper86_copies318 a h).2.2.2.1
  have c10180 := (publicBatchWrapper86_copies318 a h).2.2.2.2.1
  have e_147_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_14
  simp only [← c10178, ← c10179, ← c10180] at e_147_14
  have hr := e_147_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 63) = band (a (.wire 147 59)) (a (.wire 13 75)) := by
  have c10181 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.1
  have c10182 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.1
  have c10183 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.1
  have e_147_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_15
  simp only [← c10181, ← c10182, ← c10183] at e_147_15
  have hr := e_147_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 67) = band (a (.wire 147 63)) (a (.wire 14 39)) := by
  have c10184 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.1
  have c10185 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.1
  have c10186 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_147_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_16
  simp only [← c10184, ← c10185, ← c10186] at e_147_16
  have hr := e_147_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 71) = band (a (.wire 147 67)) (a (.wire 16 3)) := by
  have c10187 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10188 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10189 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_17
  simp only [← c10187, ← c10188, ← c10189] at e_147_17
  have hr := e_147_17
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 75) = band (a (.wire 147 71)) (a (.wire 16 47)) := by
  have c10190 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10191 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10192 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_18
  simp only [← c10190, ← c10191, ← c10192] at e_147_18
  have hr := e_147_18
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 147 79) = band (a (.wire 147 75)) (a (.wire 18 11)) := by
  have c10193 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10194 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10195 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_147_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row147 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_147_19
  simp only [← c10193, ← c10194, ← c10195] at e_147_19
  have hr := e_147_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 3) = band (a (.wire 147 79)) (a (.wire 18 55)) := by
  have c10196 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10197 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10198 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_0
  simp only [← c10196, ← c10197, ← c10198] at e_148_0
  have hr := e_148_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 7) = band (a (.wire 148 3)) (a (.wire 20 19)) := by
  have c10199 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10200 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10201 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_1
  simp only [← c10199, ← c10200, ← c10201] at e_148_1
  have hr := e_148_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 11) = band (a (.wire 148 7)) (a (.wire 20 63)) := by
  have c10202 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10203 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10204 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_2
  simp only [← c10202, ← c10203, ← c10204] at e_148_2
  have hr := e_148_2
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 15) = band (a (.wire 148 11)) (a (.wire 22 27)) := by
  have c10205 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10206 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10207 := (publicBatchWrapper86_copies318 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_148_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_3
  simp only [← c10205, ← c10206, ← c10207] at e_148_3
  have hr := e_148_3
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 19) = band (a (.wire 148 15)) (a (.wire 22 71)) := by
  have c10208 := (publicBatchWrapper86_copies319 a h).1
  have c10209 := (publicBatchWrapper86_copies319 a h).2.1
  have c10210 := (publicBatchWrapper86_copies319 a h).2.2.1
  have e_148_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_4
  simp only [← c10208, ← c10209, ← c10210] at e_148_4
  have hr := e_148_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 23) = band (a (.wire 148 19)) (a (.wire 24 35)) := by
  have c10211 := (publicBatchWrapper86_copies319 a h).2.2.2.1
  have c10212 := (publicBatchWrapper86_copies319 a h).2.2.2.2.1
  have c10213 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.1
  have e_148_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_5
  simp only [← c10211, ← c10212, ← c10213] at e_148_5
  have hr := e_148_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 27) = band (a (.wire 148 23)) (a (.wire 24 79)) := by
  have c10214 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.1
  have c10215 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.1
  have c10216 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.1
  have e_148_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_6
  simp only [← c10214, ← c10215, ← c10216] at e_148_6
  have hr := e_148_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 31) = band (a (.wire 148 27)) (a (.wire 25 43)) := by
  have c10217 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.1
  have c10218 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10219 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_7
  simp only [← c10217, ← c10218, ← c10219] at e_148_7
  have hr := e_148_7
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 35) = band (a (.wire 148 31)) (a (.wire 27 7)) := by
  have c10220 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10221 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10222 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_8
  simp only [← c10220, ← c10221, ← c10222] at e_148_8
  have hr := e_148_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 39) = band (a (.wire 148 35)) (a (.wire 27 51)) := by
  have c10223 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10224 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10225 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_9
  simp only [← c10223, ← c10224, ← c10225] at e_148_9
  have hr := e_148_9
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 43) = band (a (.wire 148 39)) (a (.wire 29 15)) := by
  have c10226 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10227 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10228 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_10
  simp only [← c10226, ← c10227, ← c10228] at e_148_10
  have hr := e_148_10
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 47) = band (a (.wire 148 43)) (a (.wire 29 59)) := by
  have c10229 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10230 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10231 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_11
  simp only [← c10229, ← c10230, ← c10231] at e_148_11
  have hr := e_148_11
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 51) = band (a (.wire 148 47)) (a (.wire 31 23)) := by
  have c10232 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10233 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10234 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_12
  simp only [← c10232, ← c10233, ← c10234] at e_148_12
  have hr := e_148_12
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 55) = band (a (.wire 148 51)) (a (.wire 31 67)) := by
  have c10235 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10236 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10237 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_13
  simp only [← c10235, ← c10236, ← c10237] at e_148_13
  have hr := e_148_13
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 59) = band (a (.wire 148 55)) (a (.wire 33 31)) := by
  have c10238 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10239 := (publicBatchWrapper86_copies319 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10240 := (publicBatchWrapper86_copies320 a h).1
  have e_148_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_14
  simp only [← c10238, ← c10239, ← c10240] at e_148_14
  have hr := e_148_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 63) = band (a (.wire 148 59)) (a (.wire 33 75)) := by
  have c10241 := (publicBatchWrapper86_copies320 a h).2.1
  have c10242 := (publicBatchWrapper86_copies320 a h).2.2.1
  have c10243 := (publicBatchWrapper86_copies320 a h).2.2.2.1
  have e_148_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_15
  simp only [← c10241, ← c10242, ← c10243] at e_148_15
  have hr := e_148_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 67) = band (a (.wire 148 63)) (a (.wire 34 39)) := by
  have c10244 := (publicBatchWrapper86_copies320 a h).2.2.2.2.1
  have c10245 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.1
  have c10246 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.1
  have e_148_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_16
  simp only [← c10244, ← c10245, ← c10246] at e_148_16
  have hr := e_148_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 71) = band (a (.wire 148 67)) (a (.wire 36 3)) := by
  have c10247 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.1
  have c10248 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.1
  have c10249 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.1
  have e_148_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_17
  simp only [← c10247, ← c10248, ← c10249] at e_148_17
  have hr := e_148_17
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 75) = band (a (.wire 148 71)) (a (.wire 36 47)) := by
  have c10250 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10251 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10252 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_18
  simp only [← c10250, ← c10251, ← c10252] at e_148_18
  have hr := e_148_18
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 148 79) = band (a (.wire 148 75)) (a (.wire 38 11)) := by
  have c10253 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10254 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10255 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_148_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row148 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_148_19
  simp only [← c10253, ← c10254, ← c10255] at e_148_19
  have hr := e_148_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2616 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 3) = band (a (.wire 148 79)) (a (.wire 38 55)) := by
  have c10256 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10257 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10258 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_0
  simp only [← c10256, ← c10257, ← c10258] at e_149_0
  have hr := e_149_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2617 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 7) = band (a (.wire 149 3)) (a (.wire 40 19)) := by
  have c10259 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10260 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10261 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_1
  simp only [← c10259, ← c10260, ← c10261] at e_149_1
  have hr := e_149_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2618 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 11) = band (a (.wire 149 7)) (a (.wire 40 63)) := by
  have c10262 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10263 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10264 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_2
  simp only [← c10262, ← c10263, ← c10264] at e_149_2
  have hr := e_149_2
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2619 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 15) = band (a (.wire 149 11)) (a (.wire 42 27)) := by
  have c10265 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10266 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10267 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_3
  simp only [← c10265, ← c10266, ← c10267] at e_149_3
  have hr := e_149_3
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2620 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 19) = band (a (.wire 149 15)) (a (.wire 42 71)) := by
  have c10268 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10269 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10270 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_4
  simp only [← c10268, ← c10269, ← c10270] at e_149_4
  have hr := e_149_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2621 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 23) = band (a (.wire 149 19)) (a (.wire 44 35)) := by
  have c10271 := (publicBatchWrapper86_copies320 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10272 := (publicBatchWrapper86_copies321 a h).1
  have c10273 := (publicBatchWrapper86_copies321 a h).2.1
  have e_149_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_5
  simp only [← c10271, ← c10272, ← c10273] at e_149_5
  have hr := e_149_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2622 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 27) = band (a (.wire 149 23)) (a (.wire 44 79)) := by
  have c10274 := (publicBatchWrapper86_copies321 a h).2.2.1
  have c10275 := (publicBatchWrapper86_copies321 a h).2.2.2.1
  have c10276 := (publicBatchWrapper86_copies321 a h).2.2.2.2.1
  have e_149_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_6
  simp only [← c10274, ← c10275, ← c10276] at e_149_6
  have hr := e_149_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2623 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 31) = band (a (.wire 149 27)) (a (.wire 45 43)) := by
  have c10277 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.1
  have c10278 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.1
  have c10279 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.1
  have e_149_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_7
  simp only [← c10277, ← c10278, ← c10279] at e_149_7
  have hr := e_149_7
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2624 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 35) = band (a (.wire 149 31)) (a (.wire 47 7)) := by
  have c10280 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.1
  have c10281 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.1
  have c10282 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_149_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_8
  simp only [← c10280, ← c10281, ← c10282] at e_149_8
  have hr := e_149_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2625 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 39) = band (a (.wire 149 35)) (a (.wire 47 51)) := by
  have c10283 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10284 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10285 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_9
  simp only [← c10283, ← c10284, ← c10285] at e_149_9
  have hr := e_149_9
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2626 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 43) = band (a (.wire 149 39)) (a (.wire 49 15)) := by
  have c10286 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10287 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10288 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_10
  simp only [← c10286, ← c10287, ← c10288] at e_149_10
  have hr := e_149_10
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2627 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 47) = band (a (.wire 149 43)) (a (.wire 49 59)) := by
  have c10289 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10290 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10291 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_11
  simp only [← c10289, ← c10290, ← c10291] at e_149_11
  have hr := e_149_11
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2628 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 51) = band (a (.wire 149 47)) (a (.wire 51 23)) := by
  have c10292 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10293 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10294 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_12
  simp only [← c10292, ← c10293, ← c10294] at e_149_12
  have hr := e_149_12
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2629 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 55) = band (a (.wire 149 51)) (a (.wire 51 67)) := by
  have c10295 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10296 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10297 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_13
  simp only [← c10295, ← c10296, ← c10297] at e_149_13
  have hr := e_149_13
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2630 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 59) = band (a (.wire 149 55)) (a (.wire 53 31)) := by
  have c10298 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10299 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10300 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_14
  simp only [← c10298, ← c10299, ← c10300] at e_149_14
  have hr := e_149_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2631 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 63) = band (a (.wire 149 59)) (a (.wire 53 75)) := by
  have c10301 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10302 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10303 := (publicBatchWrapper86_copies321 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_149_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_15
  simp only [← c10301, ← c10302, ← c10303] at e_149_15
  have hr := e_149_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2632 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 67) = band (a (.wire 149 63)) (a (.wire 54 39)) := by
  have c10304 := (publicBatchWrapper86_copies322 a h).1
  have c10305 := (publicBatchWrapper86_copies322 a h).2.1
  have c10306 := (publicBatchWrapper86_copies322 a h).2.2.1
  have e_149_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_16
  simp only [← c10304, ← c10305, ← c10306] at e_149_16
  have hr := e_149_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2633 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 71) = band (a (.wire 149 67)) (a (.wire 56 3)) := by
  have c10307 := (publicBatchWrapper86_copies322 a h).2.2.2.1
  have c10308 := (publicBatchWrapper86_copies322 a h).2.2.2.2.1
  have c10309 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.1
  have e_149_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_17
  simp only [← c10307, ← c10308, ← c10309] at e_149_17
  have hr := e_149_17
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2634 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 75) = band (a (.wire 149 71)) (a (.wire 56 47)) := by
  have c10310 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.1
  have c10311 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.1
  have c10312 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.1
  have e_149_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_18
  simp only [← c10310, ← c10311, ← c10312] at e_149_18
  have hr := e_149_18
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2635 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 149 79) = band (a (.wire 149 75)) (a (.wire 58 11)) := by
  have c10313 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.1
  have c10314 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10315 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_149_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row149 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_149_19
  simp only [← c10313, ← c10314, ← c10315] at e_149_19
  have hr := e_149_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2636 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 3) = band (a (.wire 149 79)) (a (.wire 58 55)) := by
  have c10316 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10317 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10318 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_0
  simp only [← c10316, ← c10317, ← c10318] at e_150_0
  have hr := e_150_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2637 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 7) = band (a (.wire 150 3)) (a (.wire 60 19)) := by
  have c10319 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10320 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10321 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_1
  simp only [← c10319, ← c10320, ← c10321] at e_150_1
  have hr := e_150_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2638 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 11) = band (a (.wire 150 7)) (a (.wire 60 63)) := by
  have c10322 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10323 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10324 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_2
  simp only [← c10322, ← c10323, ← c10324] at e_150_2
  have hr := e_150_2
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2639 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 15) = band (a (.wire 150 11)) (a (.wire 62 27)) := by
  have c10325 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10326 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10327 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_3
  simp only [← c10325, ← c10326, ← c10327] at e_150_3
  have hr := e_150_3
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2640 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 19) = band (a (.wire 150 15)) (a (.wire 62 71)) := by
  have c10328 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10329 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10330 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_4
  simp only [← c10328, ← c10329, ← c10330] at e_150_4
  have hr := e_150_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2641 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 23) = band (a (.wire 150 19)) (a (.wire 64 35)) := by
  have c10331 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10332 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10333 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_5
  simp only [← c10331, ← c10332, ← c10333] at e_150_5
  have hr := e_150_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2642 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 27) = band (a (.wire 150 23)) (a (.wire 64 79)) := by
  have c10334 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10335 := (publicBatchWrapper86_copies322 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10336 := (publicBatchWrapper86_copies323 a h).1
  have e_150_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_6
  simp only [← c10334, ← c10335, ← c10336] at e_150_6
  have hr := e_150_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2643 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 31) = band (a (.wire 150 27)) (a (.wire 65 43)) := by
  have c10337 := (publicBatchWrapper86_copies323 a h).2.1
  have c10338 := (publicBatchWrapper86_copies323 a h).2.2.1
  have c10339 := (publicBatchWrapper86_copies323 a h).2.2.2.1
  have e_150_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_7
  simp only [← c10337, ← c10338, ← c10339] at e_150_7
  have hr := e_150_7
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2644 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 35) = band (a (.wire 150 31)) (a (.wire 67 7)) := by
  have c10340 := (publicBatchWrapper86_copies323 a h).2.2.2.2.1
  have c10341 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.1
  have c10342 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.1
  have e_150_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_8
  simp only [← c10340, ← c10341, ← c10342] at e_150_8
  have hr := e_150_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2645 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 39) = band (a (.wire 150 35)) (a (.wire 67 51)) := by
  have c10343 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.1
  have c10344 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.1
  have c10345 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.1
  have e_150_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_9
  simp only [← c10343, ← c10344, ← c10345] at e_150_9
  have hr := e_150_9
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2646 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 43) = band (a (.wire 150 39)) (a (.wire 69 15)) := by
  have c10346 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10347 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10348 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_10
  simp only [← c10346, ← c10347, ← c10348] at e_150_10
  have hr := e_150_10
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2647 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 47) = band (a (.wire 150 43)) (a (.wire 69 59)) := by
  have c10349 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10350 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10351 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_11
  simp only [← c10349, ← c10350, ← c10351] at e_150_11
  have hr := e_150_11
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2648 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 51) = band (a (.wire 150 47)) (a (.wire 71 23)) := by
  have c10352 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10353 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10354 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_12
  simp only [← c10352, ← c10353, ← c10354] at e_150_12
  have hr := e_150_12
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2649 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 55) = band (a (.wire 150 51)) (a (.wire 71 67)) := by
  have c10355 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10356 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10357 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_13
  simp only [← c10355, ← c10356, ← c10357] at e_150_13
  have hr := e_150_13
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2650 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 59) = band (a (.wire 150 55)) (a (.wire 73 31)) := by
  have c10358 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10359 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10360 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_14
  simp only [← c10358, ← c10359, ← c10360] at e_150_14
  have hr := e_150_14
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2651 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 63) = band (a (.wire 150 59)) (a (.wire 73 75)) := by
  have c10361 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10362 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10363 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_15
  simp only [← c10361, ← c10362, ← c10363] at e_150_15
  have hr := e_150_15
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2652 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 67) = band (a (.wire 150 63)) (a (.wire 74 39)) := by
  have c10364 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10365 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10366 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_150_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_16
  simp only [← c10364, ← c10365, ← c10366] at e_150_16
  have hr := e_150_16
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2653 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 71) = band (a (.wire 150 67)) (a (.wire 76 3)) := by
  have c10367 := (publicBatchWrapper86_copies323 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10368 := (publicBatchWrapper86_copies324 a h).1
  have c10369 := (publicBatchWrapper86_copies324 a h).2.1
  have e_150_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_17
  simp only [← c10367, ← c10368, ← c10369] at e_150_17
  have hr := e_150_17
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2654 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 75) = band (a (.wire 150 71)) (a (.wire 76 47)) := by
  have c10370 := (publicBatchWrapper86_copies324 a h).2.2.1
  have c10371 := (publicBatchWrapper86_copies324 a h).2.2.2.1
  have c10372 := (publicBatchWrapper86_copies324 a h).2.2.2.2.1
  have e_150_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_18
  simp only [← c10370, ← c10371, ← c10372] at e_150_18
  have hr := e_150_18
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2655 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 150 79) = band (a (.wire 150 75)) (a (.wire 78 11)) := by
  have c10373 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.1
  have c10374 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.1
  have c10375 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.1
  have e_150_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row150 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_150_19
  simp only [← c10373, ← c10374, ← c10375] at e_150_19
  have hr := e_150_19
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2656 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 3) = band (a (.wire 150 79)) (a (.wire 78 55)) := by
  have c10376 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.1
  have c10377 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.1
  have c10378 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_151_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_0
  simp only [← c10376, ← c10377, ← c10378] at e_151_0
  have hr := e_151_0
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2657 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 7) = band (a (.wire 151 3)) (a (.wire 80 19)) := by
  have c10379 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10380 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10381 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_1
  simp only [← c10379, ← c10380, ← c10381] at e_151_1
  have hr := e_151_1
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2658 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 11) = band (a (.wire 151 7)) (a (.wire 80 63)) := by
  have c10382 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10383 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10384 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_2
  simp only [← c10382, ← c10383, ← c10384] at e_151_2
  have hr := e_151_2
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2659 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 15) = band (a (.wire 151 11)) (a (.wire 82 27)) := by
  have c10385 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10386 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10387 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_3
  simp only [← c10385, ← c10386, ← c10387] at e_151_3
  have hr := e_151_3
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2660 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 19) = band (a (.wire 151 15)) (a (.wire 82 71)) := by
  have c10388 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10389 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10390 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_4
  simp only [← c10388, ← c10389, ← c10390] at e_151_4
  have hr := e_151_4
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2661 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 23) = band (a (.wire 151 19)) (a (.wire 84 35)) := by
  have c10391 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10392 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10393 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_5
  simp only [← c10391, ← c10392, ← c10393] at e_151_5
  have hr := e_151_5
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2662 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 27) = band (a (.wire 151 23)) (a (.wire 84 79)) := by
  have c10394 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10395 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10396 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_6
  simp only [← c10394, ← c10395, ← c10396] at e_151_6
  have hr := e_151_6
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2663 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 31) = band (a (.wire 151 27)) (a (.wire 85 43)) := by
  have c10397 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10398 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10399 := (publicBatchWrapper86_copies324 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_151_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_7
  simp only [← c10397, ← c10398, ← c10399] at e_151_7
  have hr := e_151_7
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2664 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 35) = band (a (.wire 151 31)) (a (.wire 87 7)) := by
  have c10400 := (publicBatchWrapper86_copies325 a h).1
  have c10401 := (publicBatchWrapper86_copies325 a h).2.1
  have c10402 := (publicBatchWrapper86_copies325 a h).2.2.1
  have e_151_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_8
  simp only [← c10400, ← c10401, ← c10402] at e_151_8
  have hr := e_151_8
  simp only [band]
  linear_combination hr

theorem publicBatchWrapper86_f2665 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 39) = a (.wire 151 35) * a (.virt 17206) := by
  have c10403 := (publicBatchWrapper86_copies325 a h).2.2.2.1
  have c10404 := (publicBatchWrapper86_copies325 a h).2.2.2.2.1
  have c10405 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.1
  have e_151_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_9
  simp only [← c10403, ← c10404, ← c10405] at e_151_9
  have hr := e_151_9
  linear_combination hr

theorem publicBatchWrapper86_f2666 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 39) = a (.virt 200) := by
  have c10406 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.1
  exact c10406

theorem publicBatchWrapper86_f2667 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 43) = a (.wire 151 35) * a (.virt 17207) := by
  have c10407 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.1
  have c10408 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.1
  have c10409 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.1
  have e_151_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_10
  simp only [← c10407, ← c10408, ← c10409] at e_151_10
  have hr := e_151_10
  linear_combination hr

theorem publicBatchWrapper86_f2668 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 43) = a (.virt 200) := by
  have c10410 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.1
  exact c10410

theorem publicBatchWrapper86_f2669 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 47) = a (.wire 151 35) * a (.virt 17208) := by
  have c10411 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10412 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10413 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_11
  simp only [← c10411, ← c10412, ← c10413] at e_151_11
  have hr := e_151_11
  linear_combination hr

theorem publicBatchWrapper86_f2670 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 47) = a (.virt 200) := by
  have c10414 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10414

theorem publicBatchWrapper86_f2671 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 51) = a (.wire 151 35) * a (.virt 17209) := by
  have c10415 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10416 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10417 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_12
  simp only [← c10415, ← c10416, ← c10417] at e_151_12
  have hr := e_151_12
  linear_combination hr

theorem publicBatchWrapper86_f2672 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 51) = a (.virt 200) := by
  have c10418 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10418

theorem publicBatchWrapper86_f2673 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 55) = a (.wire 151 35) * a (.virt 17210) := by
  have c10419 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10420 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10421 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_13
  simp only [← c10419, ← c10420, ← c10421] at e_151_13
  have hr := e_151_13
  linear_combination hr

theorem publicBatchWrapper86_f2674 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 55) = a (.virt 200) := by
  have c10422 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10422

theorem publicBatchWrapper86_f2675 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 59) = a (.wire 151 35) * a (.virt 17211) := by
  have c10423 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10424 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10425 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_14
  simp only [← c10423, ← c10424, ← c10425] at e_151_14
  have hr := e_151_14
  linear_combination hr

theorem publicBatchWrapper86_f2676 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 59) = a (.virt 200) := by
  have c10426 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10426

theorem publicBatchWrapper86_f2677 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 63) = a (.wire 151 35) * a (.virt 17212) := by
  have c10427 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10428 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10429 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_151_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_15
  simp only [← c10427, ← c10428, ← c10429] at e_151_15
  have hr := e_151_15
  linear_combination hr

theorem publicBatchWrapper86_f2678 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 63) = a (.virt 200) := by
  have c10430 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  exact c10430

theorem publicBatchWrapper86_f2679 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 67) = a (.wire 1 35) * a (.virt 9) := by
  have c10431 := (publicBatchWrapper86_copies325 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10432 := (publicBatchWrapper86_copies326 a h).1
  have c10433 := (publicBatchWrapper86_copies326 a h).2.1
  have e_151_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_16
  simp only [← c10431, ← c10432, ← c10433] at e_151_16
  have hr := e_151_16
  linear_combination hr

theorem publicBatchWrapper86_f2680 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 71) = a (.wire 1 35) * a (.virt 10) := by
  have c10434 := (publicBatchWrapper86_copies326 a h).2.2.1
  have c10435 := (publicBatchWrapper86_copies326 a h).2.2.2.1
  have c10436 := (publicBatchWrapper86_copies326 a h).2.2.2.2.1
  have e_151_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_17
  simp only [← c10434, ← c10435, ← c10436] at e_151_17
  have hr := e_151_17
  linear_combination hr

theorem publicBatchWrapper86_f2681 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 75) = a (.wire 1 35) * a (.virt 11) := by
  have c10437 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.1
  have c10438 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.1
  have c10439 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.1
  have e_151_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_18
  simp only [← c10437, ← c10438, ← c10439] at e_151_18
  have hr := e_151_18
  linear_combination hr

theorem publicBatchWrapper86_f2682 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 79) = a (.wire 1 35) * a (.virt 12) := by
  have c10440 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.1
  have c10441 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.1
  have c10442 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.1
  have e_151_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row151 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_151_19
  simp only [← c10440, ← c10441, ← c10442] at e_151_19
  have hr := e_151_19
  linear_combination hr

theorem publicBatchWrapper86_f2683 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 3) = a (.wire 1 35) * a (.virt 14) := by
  have c10443 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10444 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10445 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_0
  simp only [← c10443, ← c10444, ← c10445] at e_152_0
  have hr := e_152_0
  linear_combination hr

theorem publicBatchWrapper86_f2684 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 7) = a (.wire 1 35) * a (.virt 15) := by
  have c10446 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10447 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10448 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_1
  simp only [← c10446, ← c10447, ← c10448] at e_152_1
  have hr := e_152_1
  linear_combination hr

theorem publicBatchWrapper86_f2685 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 11) = a (.wire 1 35) * a (.virt 16) := by
  have c10449 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10450 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10451 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_2
  simp only [← c10449, ← c10450, ← c10451] at e_152_2
  have hr := e_152_2
  linear_combination hr

theorem publicBatchWrapper86_f2686 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 15) = a (.wire 1 35) * a (.virt 17) := by
  have c10452 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10453 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10454 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_3
  simp only [← c10452, ← c10453, ← c10454] at e_152_3
  have hr := e_152_3
  linear_combination hr

theorem publicBatchWrapper86_f2687 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 19) = a (.wire 1 35) * a (.virt 19) := by
  have c10455 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10456 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10457 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_4
  simp only [← c10455, ← c10456, ← c10457] at e_152_4
  have hr := e_152_4
  linear_combination hr

theorem publicBatchWrapper86_f2688 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 23) = a (.wire 1 35) * a (.virt 20) := by
  have c10458 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10459 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10460 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_5
  simp only [← c10458, ← c10459, ← c10460] at e_152_5
  have hr := e_152_5
  linear_combination hr

theorem publicBatchWrapper86_f2689 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 27) = a (.wire 1 35) * a (.virt 21) := by
  have c10461 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10462 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10463 := (publicBatchWrapper86_copies326 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have e_152_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_6
  simp only [← c10461, ← c10462, ← c10463] at e_152_6
  have hr := e_152_6
  linear_combination hr

theorem publicBatchWrapper86_f2690 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 31) = a (.wire 1 35) * a (.virt 22) := by
  have c10464 := (publicBatchWrapper86_copies327 a h).1
  have c10465 := (publicBatchWrapper86_copies327 a h).2.1
  have c10466 := (publicBatchWrapper86_copies327 a h).2.2.1
  have e_152_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_7
  simp only [← c10464, ← c10465, ← c10466] at e_152_7
  have hr := e_152_7
  linear_combination hr

theorem publicBatchWrapper86_f2691 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 35) = a (.wire 1 35) * a (.virt 24) := by
  have c10467 := (publicBatchWrapper86_copies327 a h).2.2.2.1
  have c10468 := (publicBatchWrapper86_copies327 a h).2.2.2.2.1
  have c10469 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.1
  have e_152_8 := arithEq_of_rows h (i := 8) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_8
  simp only [← c10467, ← c10468, ← c10469] at e_152_8
  have hr := e_152_8
  linear_combination hr

theorem publicBatchWrapper86_f2692 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 39) = a (.wire 1 35) * a (.virt 25) := by
  have c10470 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.1
  have c10471 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.1
  have c10472 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.1
  have e_152_9 := arithEq_of_rows h (i := 9) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_9
  simp only [← c10470, ← c10471, ← c10472] at e_152_9
  have hr := e_152_9
  linear_combination hr

theorem publicBatchWrapper86_f2693 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 43) = a (.wire 1 35) * a (.virt 26) := by
  have c10473 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.1
  have c10474 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10475 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_10 := arithEq_of_rows h (i := 10) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_10
  simp only [← c10473, ← c10474, ← c10475] at e_152_10
  have hr := e_152_10
  linear_combination hr

theorem publicBatchWrapper86_f2694 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 47) = a (.wire 1 35) * a (.virt 27) := by
  have c10476 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10477 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10478 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_11 := arithEq_of_rows h (i := 11) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_11
  simp only [← c10476, ← c10477, ← c10478] at e_152_11
  have hr := e_152_11
  linear_combination hr

theorem publicBatchWrapper86_f2695 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 51) = a (.wire 1 35) * a (.virt 29) := by
  have c10479 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10480 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10481 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_12 := arithEq_of_rows h (i := 12) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_12
  simp only [← c10479, ← c10480, ← c10481] at e_152_12
  have hr := e_152_12
  linear_combination hr

theorem publicBatchWrapper86_f2696 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 55) = a (.wire 1 35) * a (.virt 30) := by
  have c10482 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10483 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10484 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_13 := arithEq_of_rows h (i := 13) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_13
  simp only [← c10482, ← c10483, ← c10484] at e_152_13
  have hr := e_152_13
  linear_combination hr

theorem publicBatchWrapper86_f2697 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 59) = a (.wire 1 35) * a (.virt 31) := by
  have c10485 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10486 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10487 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_14 := arithEq_of_rows h (i := 14) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_14
  simp only [← c10485, ← c10486, ← c10487] at e_152_14
  have hr := e_152_14
  linear_combination hr

theorem publicBatchWrapper86_f2698 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 63) = a (.wire 1 35) * a (.virt 32) := by
  have c10488 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10489 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10490 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_15 := arithEq_of_rows h (i := 15) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_15
  simp only [← c10488, ← c10489, ← c10490] at e_152_15
  have hr := e_152_15
  linear_combination hr

theorem publicBatchWrapper86_f2699 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 67) = a (.wire 1 35) * a (.virt 34) := by
  have c10491 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10492 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10493 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_152_16 := arithEq_of_rows h (i := 16) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_16
  simp only [← c10491, ← c10492, ← c10493] at e_152_16
  have hr := e_152_16
  linear_combination hr

theorem publicBatchWrapper86_f2700 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 71) = a (.wire 1 35) * a (.virt 35) := by
  have c10494 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10495 := (publicBatchWrapper86_copies327 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2
  have c10496 := (publicBatchWrapper86_copies328 a h).1
  have e_152_17 := arithEq_of_rows h (i := 17) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_17
  simp only [← c10494, ← c10495, ← c10496] at e_152_17
  have hr := e_152_17
  linear_combination hr

theorem publicBatchWrapper86_f2701 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 75) = a (.wire 1 35) * a (.virt 36) := by
  have c10497 := (publicBatchWrapper86_copies328 a h).2.1
  have c10498 := (publicBatchWrapper86_copies328 a h).2.2.1
  have c10499 := (publicBatchWrapper86_copies328 a h).2.2.2.1
  have e_152_18 := arithEq_of_rows h (i := 18) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_18
  simp only [← c10497, ← c10498, ← c10499] at e_152_18
  have hr := e_152_18
  linear_combination hr

theorem publicBatchWrapper86_f2702 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 152 79) = a (.wire 1 35) * a (.virt 37) := by
  have c10500 := (publicBatchWrapper86_copies328 a h).2.2.2.2.1
  have c10501 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.1
  have c10502 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.1
  have e_152_19 := arithEq_of_rows h (i := 19) publicBatchWrapper86_row152 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_152_19
  simp only [← c10500, ← c10501, ← c10502] at e_152_19
  have hr := e_152_19
  linear_combination hr

theorem publicBatchWrapper86_f2703 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 3) = a (.wire 1 35) * a (.virt 39) := by
  have c10503 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.1
  have c10504 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.1
  have c10505 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.1
  have e_153_0 := arithEq_of_rows h (i := 0) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_0
  simp only [← c10503, ← c10504, ← c10505] at e_153_0
  have hr := e_153_0
  linear_combination hr

theorem publicBatchWrapper86_f2704 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 7) = a (.wire 1 35) * a (.virt 40) := by
  have c10506 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.1
  have c10507 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.1
  have c10508 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_1 := arithEq_of_rows h (i := 1) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_1
  simp only [← c10506, ← c10507, ← c10508] at e_153_1
  have hr := e_153_1
  linear_combination hr

theorem publicBatchWrapper86_f2705 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 11) = a (.wire 1 35) * a (.virt 41) := by
  have c10509 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10510 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10511 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_2 := arithEq_of_rows h (i := 2) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_2
  simp only [← c10509, ← c10510, ← c10511] at e_153_2
  have hr := e_153_2
  linear_combination hr

theorem publicBatchWrapper86_f2706 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 15) = a (.wire 1 35) * a (.virt 42) := by
  have c10512 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10513 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10514 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_3 := arithEq_of_rows h (i := 3) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_3
  simp only [← c10512, ← c10513, ← c10514] at e_153_3
  have hr := e_153_3
  linear_combination hr

theorem publicBatchWrapper86_f2707 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 19) = a (.wire 1 35) * a (.virt 44) := by
  have c10515 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10516 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10517 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_4 := arithEq_of_rows h (i := 4) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_4
  simp only [← c10515, ← c10516, ← c10517] at e_153_4
  have hr := e_153_4
  linear_combination hr

theorem publicBatchWrapper86_f2708 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 23) = a (.wire 1 35) * a (.virt 45) := by
  have c10518 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10519 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10520 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_5 := arithEq_of_rows h (i := 5) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_5
  simp only [← c10518, ← c10519, ← c10520] at e_153_5
  have hr := e_153_5
  linear_combination hr

theorem publicBatchWrapper86_f2709 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 27) = a (.wire 1 35) * a (.virt 46) := by
  have c10521 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10522 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10523 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_6 := arithEq_of_rows h (i := 6) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_6
  simp only [← c10521, ← c10522, ← c10523] at e_153_6
  have hr := e_153_6
  linear_combination hr

theorem publicBatchWrapper86_f2710 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 153 31) = a (.wire 1 35) * a (.virt 47) := by
  have c10524 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10525 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have c10526 := (publicBatchWrapper86_copies328 a h).2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.2.1
  have e_153_7 := arithEq_of_rows h (i := 7) publicBatchWrapper86_row153 (by decide)
  simp only [Nat.reduceMul, Nat.reduceAdd] at e_153_7
  simp only [← c10524, ← c10525, ← c10526] at e_153_7
  have hr := e_153_7
  linear_combination hr

end Plonky2Spec.Generated
