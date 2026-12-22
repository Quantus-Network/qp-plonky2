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
import Plonky2Spec.Generated.PublicBatchWrapper86.Circuit

namespace Plonky2Spec.Generated

open Plonky2Spec.Wiring

set_option maxRecDepth 200000

set_option maxHeartbeats 0

set_option linter.all false

set_option Elab.async false

variable {p : ℕ} [Fact p.Prime]

theorem publicBatchWrapper86_copies1388 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 2170) = a (.wire 718 17) ∧ a (.wire 10 75) = a (.wire 718 18) ∧ a (.wire 10 75) = a (.wire 718 20) ∧ a (.virt 2171) = a (.wire 718 21) ∧ a (.wire 10 75) = a (.wire 718 22) ∧ a (.wire 10 75) = a (.wire 718 24) ∧ a (.virt 2172) = a (.wire 718 25) ∧ a (.wire 10 75) = a (.wire 718 26) ∧ a (.wire 10 75) = a (.wire 718 28) ∧ a (.virt 2173) = a (.wire 718 29) ∧ a (.wire 10 75) = a (.wire 718 30) ∧ a (.wire 10 75) = a (.wire 718 32) ∧ a (.virt 2174) = a (.wire 718 33) ∧ a (.wire 10 75) = a (.wire 718 34) ∧ a (.wire 10 75) = a (.wire 718 36) ∧ a (.virt 2175) = a (.wire 718 37) ∧ a (.wire 10 75) = a (.wire 718 38) ∧ a (.wire 10 75) = a (.wire 718 40) ∧ a (.virt 2176) = a (.wire 718 41) ∧ a (.wire 10 75) = a (.wire 718 42) ∧ a (.wire 10 75) = a (.wire 718 44) ∧ a (.virt 2177) = a (.wire 718 45) ∧ a (.wire 10 75) = a (.wire 718 46) ∧ a (.wire 10 75) = a (.wire 718 48) ∧ a (.virt 2178) = a (.wire 718 49) ∧ a (.wire 10 75) = a (.wire 718 50) ∧ a (.wire 10 75) = a (.wire 718 52) ∧ a (.virt 2179) = a (.wire 718 53) ∧ a (.wire 10 75) = a (.wire 718 54) ∧ a (.wire 10 75) = a (.wire 718 56) ∧ a (.virt 2180) = a (.wire 718 57) ∧ a (.wire 10 75) = a (.wire 718 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1388, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1388, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1389 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 10 75) = a (.wire 718 60) ∧ a (.virt 2181) = a (.wire 718 61) ∧ a (.wire 10 75) = a (.wire 718 62) ∧ a (.wire 10 75) = a (.wire 718 64) ∧ a (.virt 2182) = a (.wire 718 65) ∧ a (.wire 10 75) = a (.wire 718 66) ∧ a (.wire 10 75) = a (.wire 718 68) ∧ a (.virt 2183) = a (.wire 718 69) ∧ a (.wire 10 75) = a (.wire 718 70) ∧ a (.wire 10 75) = a (.wire 718 72) ∧ a (.virt 2184) = a (.wire 718 73) ∧ a (.wire 10 75) = a (.wire 718 74) ∧ a (.wire 10 75) = a (.wire 718 76) ∧ a (.virt 2185) = a (.wire 718 77) ∧ a (.wire 10 75) = a (.wire 718 78) ∧ a (.wire 10 75) = a (.wire 719 0) ∧ a (.virt 2186) = a (.wire 719 1) ∧ a (.wire 10 75) = a (.wire 719 2) ∧ a (.wire 10 75) = a (.wire 719 4) ∧ a (.virt 2187) = a (.wire 719 5) ∧ a (.wire 10 75) = a (.wire 719 6) ∧ a (.wire 10 75) = a (.wire 719 8) ∧ a (.virt 2188) = a (.wire 719 9) ∧ a (.wire 10 75) = a (.wire 719 10) ∧ a (.wire 10 75) = a (.wire 719 12) ∧ a (.virt 2189) = a (.wire 719 13) ∧ a (.wire 10 75) = a (.wire 719 14) ∧ a (.wire 10 75) = a (.wire 719 16) ∧ a (.virt 2190) = a (.wire 719 17) ∧ a (.wire 10 75) = a (.wire 719 18) ∧ a (.wire 10 75) = a (.wire 719 20) ∧ a (.virt 2191) = a (.wire 719 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1389, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1389, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1390 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 10 75) = a (.wire 719 22) ∧ a (.wire 10 75) = a (.wire 719 24) ∧ a (.virt 2192) = a (.wire 719 25) ∧ a (.wire 10 75) = a (.wire 719 26) ∧ a (.wire 10 75) = a (.wire 719 28) ∧ a (.virt 2193) = a (.wire 719 29) ∧ a (.wire 10 75) = a (.wire 719 30) ∧ a (.wire 10 75) = a (.wire 719 32) ∧ a (.virt 2194) = a (.wire 719 33) ∧ a (.wire 10 75) = a (.wire 719 34) ∧ a (.wire 10 75) = a (.wire 719 36) ∧ a (.virt 2195) = a (.wire 719 37) ∧ a (.wire 10 75) = a (.wire 719 38) ∧ a (.wire 10 75) = a (.wire 719 40) ∧ a (.virt 2196) = a (.wire 719 41) ∧ a (.wire 10 75) = a (.wire 719 42) ∧ a (.wire 10 75) = a (.wire 719 44) ∧ a (.virt 2197) = a (.wire 719 45) ∧ a (.wire 10 75) = a (.wire 719 46) ∧ a (.wire 10 75) = a (.wire 719 48) ∧ a (.virt 2198) = a (.wire 719 49) ∧ a (.wire 10 75) = a (.wire 719 50) ∧ a (.wire 10 75) = a (.wire 719 52) ∧ a (.virt 2199) = a (.wire 719 53) ∧ a (.wire 10 75) = a (.wire 719 54) ∧ a (.wire 10 75) = a (.wire 719 56) ∧ a (.virt 2200) = a (.wire 719 57) ∧ a (.wire 10 75) = a (.wire 719 58) ∧ a (.wire 10 75) = a (.wire 719 60) ∧ a (.virt 2201) = a (.wire 719 61) ∧ a (.wire 10 75) = a (.wire 719 62) ∧ a (.wire 12 31) = a (.wire 719 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1390, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1390, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1391 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 2370) = a (.wire 719 65) ∧ a (.wire 12 31) = a (.wire 719 66) ∧ a (.wire 12 31) = a (.wire 719 68) ∧ a (.virt 2371) = a (.wire 719 69) ∧ a (.wire 12 31) = a (.wire 719 70) ∧ a (.wire 12 31) = a (.wire 719 72) ∧ a (.virt 2372) = a (.wire 719 73) ∧ a (.wire 12 31) = a (.wire 719 74) ∧ a (.wire 12 31) = a (.wire 719 76) ∧ a (.virt 2373) = a (.wire 719 77) ∧ a (.wire 12 31) = a (.wire 719 78) ∧ a (.wire 12 31) = a (.wire 720 0) ∧ a (.virt 2374) = a (.wire 720 1) ∧ a (.wire 12 31) = a (.wire 720 2) ∧ a (.wire 12 31) = a (.wire 720 4) ∧ a (.virt 2375) = a (.wire 720 5) ∧ a (.wire 12 31) = a (.wire 720 6) ∧ a (.wire 12 31) = a (.wire 720 8) ∧ a (.virt 2376) = a (.wire 720 9) ∧ a (.wire 12 31) = a (.wire 720 10) ∧ a (.wire 12 31) = a (.wire 720 12) ∧ a (.virt 2377) = a (.wire 720 13) ∧ a (.wire 12 31) = a (.wire 720 14) ∧ a (.wire 12 31) = a (.wire 720 16) ∧ a (.virt 2378) = a (.wire 720 17) ∧ a (.wire 12 31) = a (.wire 720 18) ∧ a (.wire 12 31) = a (.wire 720 20) ∧ a (.virt 2379) = a (.wire 720 21) ∧ a (.wire 12 31) = a (.wire 720 22) ∧ a (.wire 12 31) = a (.wire 720 24) ∧ a (.virt 2380) = a (.wire 720 25) ∧ a (.wire 12 31) = a (.wire 720 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1391, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1391, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1392 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 12 31) = a (.wire 720 28) ∧ a (.virt 2381) = a (.wire 720 29) ∧ a (.wire 12 31) = a (.wire 720 30) ∧ a (.wire 12 31) = a (.wire 720 32) ∧ a (.virt 2382) = a (.wire 720 33) ∧ a (.wire 12 31) = a (.wire 720 34) ∧ a (.wire 12 31) = a (.wire 720 36) ∧ a (.virt 2383) = a (.wire 720 37) ∧ a (.wire 12 31) = a (.wire 720 38) ∧ a (.wire 12 31) = a (.wire 720 40) ∧ a (.virt 2384) = a (.wire 720 41) ∧ a (.wire 12 31) = a (.wire 720 42) ∧ a (.wire 12 31) = a (.wire 720 44) ∧ a (.virt 2385) = a (.wire 720 45) ∧ a (.wire 12 31) = a (.wire 720 46) ∧ a (.wire 12 31) = a (.wire 720 48) ∧ a (.virt 2386) = a (.wire 720 49) ∧ a (.wire 12 31) = a (.wire 720 50) ∧ a (.wire 12 31) = a (.wire 720 52) ∧ a (.virt 2387) = a (.wire 720 53) ∧ a (.wire 12 31) = a (.wire 720 54) ∧ a (.wire 12 31) = a (.wire 720 56) ∧ a (.virt 2388) = a (.wire 720 57) ∧ a (.wire 12 31) = a (.wire 720 58) ∧ a (.wire 12 31) = a (.wire 720 60) ∧ a (.virt 2389) = a (.wire 720 61) ∧ a (.wire 12 31) = a (.wire 720 62) ∧ a (.wire 12 31) = a (.wire 720 64) ∧ a (.virt 2390) = a (.wire 720 65) ∧ a (.wire 12 31) = a (.wire 720 66) ∧ a (.wire 12 31) = a (.wire 720 68) ∧ a (.virt 2391) = a (.wire 720 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1392, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1392, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1393 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 12 31) = a (.wire 720 70) ∧ a (.wire 12 31) = a (.wire 720 72) ∧ a (.virt 2392) = a (.wire 720 73) ∧ a (.wire 12 31) = a (.wire 720 74) ∧ a (.wire 12 31) = a (.wire 720 76) ∧ a (.virt 2393) = a (.wire 720 77) ∧ a (.wire 12 31) = a (.wire 720 78) ∧ a (.wire 12 31) = a (.wire 721 0) ∧ a (.virt 2394) = a (.wire 721 1) ∧ a (.wire 12 31) = a (.wire 721 2) ∧ a (.wire 12 31) = a (.wire 721 4) ∧ a (.virt 2395) = a (.wire 721 5) ∧ a (.wire 12 31) = a (.wire 721 6) ∧ a (.wire 12 31) = a (.wire 721 8) ∧ a (.virt 2396) = a (.wire 721 9) ∧ a (.wire 12 31) = a (.wire 721 10) ∧ a (.wire 12 31) = a (.wire 721 12) ∧ a (.virt 2397) = a (.wire 721 13) ∧ a (.wire 12 31) = a (.wire 721 14) ∧ a (.wire 12 31) = a (.wire 721 16) ∧ a (.virt 2398) = a (.wire 721 17) ∧ a (.wire 12 31) = a (.wire 721 18) ∧ a (.wire 12 31) = a (.wire 721 20) ∧ a (.virt 2399) = a (.wire 721 21) ∧ a (.wire 12 31) = a (.wire 721 22) ∧ a (.wire 12 31) = a (.wire 721 24) ∧ a (.virt 2400) = a (.wire 721 25) ∧ a (.wire 12 31) = a (.wire 721 26) ∧ a (.wire 12 31) = a (.wire 721 28) ∧ a (.virt 2401) = a (.wire 721 29) ∧ a (.wire 12 31) = a (.wire 721 30) ∧ a (.wire 12 67) = a (.wire 721 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1393, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1393, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1394 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 2570) = a (.wire 721 33) ∧ a (.wire 12 67) = a (.wire 721 34) ∧ a (.wire 12 67) = a (.wire 721 36) ∧ a (.virt 2571) = a (.wire 721 37) ∧ a (.wire 12 67) = a (.wire 721 38) ∧ a (.wire 12 67) = a (.wire 721 40) ∧ a (.virt 2572) = a (.wire 721 41) ∧ a (.wire 12 67) = a (.wire 721 42) ∧ a (.wire 12 67) = a (.wire 721 44) ∧ a (.virt 2573) = a (.wire 721 45) ∧ a (.wire 12 67) = a (.wire 721 46) ∧ a (.wire 12 67) = a (.wire 721 48) ∧ a (.virt 2574) = a (.wire 721 49) ∧ a (.wire 12 67) = a (.wire 721 50) ∧ a (.wire 12 67) = a (.wire 721 52) ∧ a (.virt 2575) = a (.wire 721 53) ∧ a (.wire 12 67) = a (.wire 721 54) ∧ a (.wire 12 67) = a (.wire 721 56) ∧ a (.virt 2576) = a (.wire 721 57) ∧ a (.wire 12 67) = a (.wire 721 58) ∧ a (.wire 12 67) = a (.wire 721 60) ∧ a (.virt 2577) = a (.wire 721 61) ∧ a (.wire 12 67) = a (.wire 721 62) ∧ a (.wire 12 67) = a (.wire 721 64) ∧ a (.virt 2578) = a (.wire 721 65) ∧ a (.wire 12 67) = a (.wire 721 66) ∧ a (.wire 12 67) = a (.wire 721 68) ∧ a (.virt 2579) = a (.wire 721 69) ∧ a (.wire 12 67) = a (.wire 721 70) ∧ a (.wire 12 67) = a (.wire 721 72) ∧ a (.virt 2580) = a (.wire 721 73) ∧ a (.wire 12 67) = a (.wire 721 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1394, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1394, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1395 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 12 67) = a (.wire 721 76) ∧ a (.virt 2581) = a (.wire 721 77) ∧ a (.wire 12 67) = a (.wire 721 78) ∧ a (.wire 12 67) = a (.wire 722 0) ∧ a (.virt 2582) = a (.wire 722 1) ∧ a (.wire 12 67) = a (.wire 722 2) ∧ a (.wire 12 67) = a (.wire 722 4) ∧ a (.virt 2583) = a (.wire 722 5) ∧ a (.wire 12 67) = a (.wire 722 6) ∧ a (.wire 12 67) = a (.wire 722 8) ∧ a (.virt 2584) = a (.wire 722 9) ∧ a (.wire 12 67) = a (.wire 722 10) ∧ a (.wire 12 67) = a (.wire 722 12) ∧ a (.virt 2585) = a (.wire 722 13) ∧ a (.wire 12 67) = a (.wire 722 14) ∧ a (.wire 12 67) = a (.wire 722 16) ∧ a (.virt 2586) = a (.wire 722 17) ∧ a (.wire 12 67) = a (.wire 722 18) ∧ a (.wire 12 67) = a (.wire 722 20) ∧ a (.virt 2587) = a (.wire 722 21) ∧ a (.wire 12 67) = a (.wire 722 22) ∧ a (.wire 12 67) = a (.wire 722 24) ∧ a (.virt 2588) = a (.wire 722 25) ∧ a (.wire 12 67) = a (.wire 722 26) ∧ a (.wire 12 67) = a (.wire 722 28) ∧ a (.virt 2589) = a (.wire 722 29) ∧ a (.wire 12 67) = a (.wire 722 30) ∧ a (.wire 12 67) = a (.wire 722 32) ∧ a (.virt 2590) = a (.wire 722 33) ∧ a (.wire 12 67) = a (.wire 722 34) ∧ a (.wire 12 67) = a (.wire 722 36) ∧ a (.virt 2591) = a (.wire 722 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1395, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1395, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1396 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 12 67) = a (.wire 722 38) ∧ a (.wire 12 67) = a (.wire 722 40) ∧ a (.virt 2592) = a (.wire 722 41) ∧ a (.wire 12 67) = a (.wire 722 42) ∧ a (.wire 12 67) = a (.wire 722 44) ∧ a (.virt 2593) = a (.wire 722 45) ∧ a (.wire 12 67) = a (.wire 722 46) ∧ a (.wire 12 67) = a (.wire 722 48) ∧ a (.virt 2594) = a (.wire 722 49) ∧ a (.wire 12 67) = a (.wire 722 50) ∧ a (.wire 12 67) = a (.wire 722 52) ∧ a (.virt 2595) = a (.wire 722 53) ∧ a (.wire 12 67) = a (.wire 722 54) ∧ a (.wire 12 67) = a (.wire 722 56) ∧ a (.virt 2596) = a (.wire 722 57) ∧ a (.wire 12 67) = a (.wire 722 58) ∧ a (.wire 12 67) = a (.wire 722 60) ∧ a (.virt 2597) = a (.wire 722 61) ∧ a (.wire 12 67) = a (.wire 722 62) ∧ a (.wire 12 67) = a (.wire 722 64) ∧ a (.virt 2598) = a (.wire 722 65) ∧ a (.wire 12 67) = a (.wire 722 66) ∧ a (.wire 12 67) = a (.wire 722 68) ∧ a (.virt 2599) = a (.wire 722 69) ∧ a (.wire 12 67) = a (.wire 722 70) ∧ a (.wire 12 67) = a (.wire 722 72) ∧ a (.virt 2600) = a (.wire 722 73) ∧ a (.wire 12 67) = a (.wire 722 74) ∧ a (.wire 12 67) = a (.wire 722 76) ∧ a (.virt 2601) = a (.wire 722 77) ∧ a (.wire 12 67) = a (.wire 722 78) ∧ a (.wire 15 23) = a (.wire 723 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1396, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1396, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1397 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 2770) = a (.wire 723 1) ∧ a (.wire 15 23) = a (.wire 723 2) ∧ a (.wire 15 23) = a (.wire 723 4) ∧ a (.virt 2771) = a (.wire 723 5) ∧ a (.wire 15 23) = a (.wire 723 6) ∧ a (.wire 15 23) = a (.wire 723 8) ∧ a (.virt 2772) = a (.wire 723 9) ∧ a (.wire 15 23) = a (.wire 723 10) ∧ a (.wire 15 23) = a (.wire 723 12) ∧ a (.virt 2773) = a (.wire 723 13) ∧ a (.wire 15 23) = a (.wire 723 14) ∧ a (.wire 15 23) = a (.wire 723 16) ∧ a (.virt 2774) = a (.wire 723 17) ∧ a (.wire 15 23) = a (.wire 723 18) ∧ a (.wire 15 23) = a (.wire 723 20) ∧ a (.virt 2775) = a (.wire 723 21) ∧ a (.wire 15 23) = a (.wire 723 22) ∧ a (.wire 15 23) = a (.wire 723 24) ∧ a (.virt 2776) = a (.wire 723 25) ∧ a (.wire 15 23) = a (.wire 723 26) ∧ a (.wire 15 23) = a (.wire 723 28) ∧ a (.virt 2777) = a (.wire 723 29) ∧ a (.wire 15 23) = a (.wire 723 30) ∧ a (.wire 15 23) = a (.wire 723 32) ∧ a (.virt 2778) = a (.wire 723 33) ∧ a (.wire 15 23) = a (.wire 723 34) ∧ a (.wire 15 23) = a (.wire 723 36) ∧ a (.virt 2779) = a (.wire 723 37) ∧ a (.wire 15 23) = a (.wire 723 38) ∧ a (.wire 15 23) = a (.wire 723 40) ∧ a (.virt 2780) = a (.wire 723 41) ∧ a (.wire 15 23) = a (.wire 723 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1397, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1397, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1398 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 15 23) = a (.wire 723 44) ∧ a (.virt 2781) = a (.wire 723 45) ∧ a (.wire 15 23) = a (.wire 723 46) ∧ a (.wire 15 23) = a (.wire 723 48) ∧ a (.virt 2782) = a (.wire 723 49) ∧ a (.wire 15 23) = a (.wire 723 50) ∧ a (.wire 15 23) = a (.wire 723 52) ∧ a (.virt 2783) = a (.wire 723 53) ∧ a (.wire 15 23) = a (.wire 723 54) ∧ a (.wire 15 23) = a (.wire 723 56) ∧ a (.virt 2784) = a (.wire 723 57) ∧ a (.wire 15 23) = a (.wire 723 58) ∧ a (.wire 15 23) = a (.wire 723 60) ∧ a (.virt 2785) = a (.wire 723 61) ∧ a (.wire 15 23) = a (.wire 723 62) ∧ a (.wire 15 23) = a (.wire 723 64) ∧ a (.virt 2786) = a (.wire 723 65) ∧ a (.wire 15 23) = a (.wire 723 66) ∧ a (.wire 15 23) = a (.wire 723 68) ∧ a (.virt 2787) = a (.wire 723 69) ∧ a (.wire 15 23) = a (.wire 723 70) ∧ a (.wire 15 23) = a (.wire 723 72) ∧ a (.virt 2788) = a (.wire 723 73) ∧ a (.wire 15 23) = a (.wire 723 74) ∧ a (.wire 15 23) = a (.wire 723 76) ∧ a (.virt 2789) = a (.wire 723 77) ∧ a (.wire 15 23) = a (.wire 723 78) ∧ a (.wire 15 23) = a (.wire 724 0) ∧ a (.virt 2790) = a (.wire 724 1) ∧ a (.wire 15 23) = a (.wire 724 2) ∧ a (.wire 15 23) = a (.wire 724 4) ∧ a (.virt 2791) = a (.wire 724 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1398, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1398, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1399 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 15 23) = a (.wire 724 6) ∧ a (.wire 15 23) = a (.wire 724 8) ∧ a (.virt 2792) = a (.wire 724 9) ∧ a (.wire 15 23) = a (.wire 724 10) ∧ a (.wire 15 23) = a (.wire 724 12) ∧ a (.virt 2793) = a (.wire 724 13) ∧ a (.wire 15 23) = a (.wire 724 14) ∧ a (.wire 15 23) = a (.wire 724 16) ∧ a (.virt 2794) = a (.wire 724 17) ∧ a (.wire 15 23) = a (.wire 724 18) ∧ a (.wire 15 23) = a (.wire 724 20) ∧ a (.virt 2795) = a (.wire 724 21) ∧ a (.wire 15 23) = a (.wire 724 22) ∧ a (.wire 15 23) = a (.wire 724 24) ∧ a (.virt 2796) = a (.wire 724 25) ∧ a (.wire 15 23) = a (.wire 724 26) ∧ a (.wire 15 23) = a (.wire 724 28) ∧ a (.virt 2797) = a (.wire 724 29) ∧ a (.wire 15 23) = a (.wire 724 30) ∧ a (.wire 15 23) = a (.wire 724 32) ∧ a (.virt 2798) = a (.wire 724 33) ∧ a (.wire 15 23) = a (.wire 724 34) ∧ a (.wire 15 23) = a (.wire 724 36) ∧ a (.virt 2799) = a (.wire 724 37) ∧ a (.wire 15 23) = a (.wire 724 38) ∧ a (.wire 15 23) = a (.wire 724 40) ∧ a (.virt 2800) = a (.wire 724 41) ∧ a (.wire 15 23) = a (.wire 724 42) ∧ a (.wire 15 23) = a (.wire 724 44) ∧ a (.virt 2801) = a (.wire 724 45) ∧ a (.wire 15 23) = a (.wire 724 46) ∧ a (.wire 15 59) = a (.wire 724 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1399, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1399, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1400 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 2970) = a (.wire 724 49) ∧ a (.wire 15 59) = a (.wire 724 50) ∧ a (.wire 15 59) = a (.wire 724 52) ∧ a (.virt 2971) = a (.wire 724 53) ∧ a (.wire 15 59) = a (.wire 724 54) ∧ a (.wire 15 59) = a (.wire 724 56) ∧ a (.virt 2972) = a (.wire 724 57) ∧ a (.wire 15 59) = a (.wire 724 58) ∧ a (.wire 15 59) = a (.wire 724 60) ∧ a (.virt 2973) = a (.wire 724 61) ∧ a (.wire 15 59) = a (.wire 724 62) ∧ a (.wire 15 59) = a (.wire 724 64) ∧ a (.virt 2974) = a (.wire 724 65) ∧ a (.wire 15 59) = a (.wire 724 66) ∧ a (.wire 15 59) = a (.wire 724 68) ∧ a (.virt 2975) = a (.wire 724 69) ∧ a (.wire 15 59) = a (.wire 724 70) ∧ a (.wire 15 59) = a (.wire 724 72) ∧ a (.virt 2976) = a (.wire 724 73) ∧ a (.wire 15 59) = a (.wire 724 74) ∧ a (.wire 15 59) = a (.wire 724 76) ∧ a (.virt 2977) = a (.wire 724 77) ∧ a (.wire 15 59) = a (.wire 724 78) ∧ a (.wire 15 59) = a (.wire 725 0) ∧ a (.virt 2978) = a (.wire 725 1) ∧ a (.wire 15 59) = a (.wire 725 2) ∧ a (.wire 15 59) = a (.wire 725 4) ∧ a (.virt 2979) = a (.wire 725 5) ∧ a (.wire 15 59) = a (.wire 725 6) ∧ a (.wire 15 59) = a (.wire 725 8) ∧ a (.virt 2980) = a (.wire 725 9) ∧ a (.wire 15 59) = a (.wire 725 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1400, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1400, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1401 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 15 59) = a (.wire 725 12) ∧ a (.virt 2981) = a (.wire 725 13) ∧ a (.wire 15 59) = a (.wire 725 14) ∧ a (.wire 15 59) = a (.wire 725 16) ∧ a (.virt 2982) = a (.wire 725 17) ∧ a (.wire 15 59) = a (.wire 725 18) ∧ a (.wire 15 59) = a (.wire 725 20) ∧ a (.virt 2983) = a (.wire 725 21) ∧ a (.wire 15 59) = a (.wire 725 22) ∧ a (.wire 15 59) = a (.wire 725 24) ∧ a (.virt 2984) = a (.wire 725 25) ∧ a (.wire 15 59) = a (.wire 725 26) ∧ a (.wire 15 59) = a (.wire 725 28) ∧ a (.virt 2985) = a (.wire 725 29) ∧ a (.wire 15 59) = a (.wire 725 30) ∧ a (.wire 15 59) = a (.wire 725 32) ∧ a (.virt 2986) = a (.wire 725 33) ∧ a (.wire 15 59) = a (.wire 725 34) ∧ a (.wire 15 59) = a (.wire 725 36) ∧ a (.virt 2987) = a (.wire 725 37) ∧ a (.wire 15 59) = a (.wire 725 38) ∧ a (.wire 15 59) = a (.wire 725 40) ∧ a (.virt 2988) = a (.wire 725 41) ∧ a (.wire 15 59) = a (.wire 725 42) ∧ a (.wire 15 59) = a (.wire 725 44) ∧ a (.virt 2989) = a (.wire 725 45) ∧ a (.wire 15 59) = a (.wire 725 46) ∧ a (.wire 15 59) = a (.wire 725 48) ∧ a (.virt 2990) = a (.wire 725 49) ∧ a (.wire 15 59) = a (.wire 725 50) ∧ a (.wire 15 59) = a (.wire 725 52) ∧ a (.virt 2991) = a (.wire 725 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1401, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1401, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1402 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 15 59) = a (.wire 725 54) ∧ a (.wire 15 59) = a (.wire 725 56) ∧ a (.virt 2992) = a (.wire 725 57) ∧ a (.wire 15 59) = a (.wire 725 58) ∧ a (.wire 15 59) = a (.wire 725 60) ∧ a (.virt 2993) = a (.wire 725 61) ∧ a (.wire 15 59) = a (.wire 725 62) ∧ a (.wire 15 59) = a (.wire 725 64) ∧ a (.virt 2994) = a (.wire 725 65) ∧ a (.wire 15 59) = a (.wire 725 66) ∧ a (.wire 15 59) = a (.wire 725 68) ∧ a (.virt 2995) = a (.wire 725 69) ∧ a (.wire 15 59) = a (.wire 725 70) ∧ a (.wire 15 59) = a (.wire 725 72) ∧ a (.virt 2996) = a (.wire 725 73) ∧ a (.wire 15 59) = a (.wire 725 74) ∧ a (.wire 15 59) = a (.wire 725 76) ∧ a (.virt 2997) = a (.wire 725 77) ∧ a (.wire 15 59) = a (.wire 725 78) ∧ a (.wire 15 59) = a (.wire 726 0) ∧ a (.virt 2998) = a (.wire 726 1) ∧ a (.wire 15 59) = a (.wire 726 2) ∧ a (.wire 15 59) = a (.wire 726 4) ∧ a (.virt 2999) = a (.wire 726 5) ∧ a (.wire 15 59) = a (.wire 726 6) ∧ a (.wire 15 59) = a (.wire 726 8) ∧ a (.virt 3000) = a (.wire 726 9) ∧ a (.wire 15 59) = a (.wire 726 10) ∧ a (.wire 15 59) = a (.wire 726 12) ∧ a (.virt 3001) = a (.wire 726 13) ∧ a (.wire 15 59) = a (.wire 726 14) ∧ a (.wire 17 15) = a (.wire 726 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1402, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1402, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1403 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 3170) = a (.wire 726 17) ∧ a (.wire 17 15) = a (.wire 726 18) ∧ a (.wire 17 15) = a (.wire 726 20) ∧ a (.virt 3171) = a (.wire 726 21) ∧ a (.wire 17 15) = a (.wire 726 22) ∧ a (.wire 17 15) = a (.wire 726 24) ∧ a (.virt 3172) = a (.wire 726 25) ∧ a (.wire 17 15) = a (.wire 726 26) ∧ a (.wire 17 15) = a (.wire 726 28) ∧ a (.virt 3173) = a (.wire 726 29) ∧ a (.wire 17 15) = a (.wire 726 30) ∧ a (.wire 17 15) = a (.wire 726 32) ∧ a (.virt 3174) = a (.wire 726 33) ∧ a (.wire 17 15) = a (.wire 726 34) ∧ a (.wire 17 15) = a (.wire 726 36) ∧ a (.virt 3175) = a (.wire 726 37) ∧ a (.wire 17 15) = a (.wire 726 38) ∧ a (.wire 17 15) = a (.wire 726 40) ∧ a (.virt 3176) = a (.wire 726 41) ∧ a (.wire 17 15) = a (.wire 726 42) ∧ a (.wire 17 15) = a (.wire 726 44) ∧ a (.virt 3177) = a (.wire 726 45) ∧ a (.wire 17 15) = a (.wire 726 46) ∧ a (.wire 17 15) = a (.wire 726 48) ∧ a (.virt 3178) = a (.wire 726 49) ∧ a (.wire 17 15) = a (.wire 726 50) ∧ a (.wire 17 15) = a (.wire 726 52) ∧ a (.virt 3179) = a (.wire 726 53) ∧ a (.wire 17 15) = a (.wire 726 54) ∧ a (.wire 17 15) = a (.wire 726 56) ∧ a (.virt 3180) = a (.wire 726 57) ∧ a (.wire 17 15) = a (.wire 726 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1403, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1403, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1404 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 17 15) = a (.wire 726 60) ∧ a (.virt 3181) = a (.wire 726 61) ∧ a (.wire 17 15) = a (.wire 726 62) ∧ a (.wire 17 15) = a (.wire 726 64) ∧ a (.virt 3182) = a (.wire 726 65) ∧ a (.wire 17 15) = a (.wire 726 66) ∧ a (.wire 17 15) = a (.wire 726 68) ∧ a (.virt 3183) = a (.wire 726 69) ∧ a (.wire 17 15) = a (.wire 726 70) ∧ a (.wire 17 15) = a (.wire 726 72) ∧ a (.virt 3184) = a (.wire 726 73) ∧ a (.wire 17 15) = a (.wire 726 74) ∧ a (.wire 17 15) = a (.wire 726 76) ∧ a (.virt 3185) = a (.wire 726 77) ∧ a (.wire 17 15) = a (.wire 726 78) ∧ a (.wire 17 15) = a (.wire 727 0) ∧ a (.virt 3186) = a (.wire 727 1) ∧ a (.wire 17 15) = a (.wire 727 2) ∧ a (.wire 17 15) = a (.wire 727 4) ∧ a (.virt 3187) = a (.wire 727 5) ∧ a (.wire 17 15) = a (.wire 727 6) ∧ a (.wire 17 15) = a (.wire 727 8) ∧ a (.virt 3188) = a (.wire 727 9) ∧ a (.wire 17 15) = a (.wire 727 10) ∧ a (.wire 17 15) = a (.wire 727 12) ∧ a (.virt 3189) = a (.wire 727 13) ∧ a (.wire 17 15) = a (.wire 727 14) ∧ a (.wire 17 15) = a (.wire 727 16) ∧ a (.virt 3190) = a (.wire 727 17) ∧ a (.wire 17 15) = a (.wire 727 18) ∧ a (.wire 17 15) = a (.wire 727 20) ∧ a (.virt 3191) = a (.wire 727 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1404, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1404, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1405 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 17 15) = a (.wire 727 22) ∧ a (.wire 17 15) = a (.wire 727 24) ∧ a (.virt 3192) = a (.wire 727 25) ∧ a (.wire 17 15) = a (.wire 727 26) ∧ a (.wire 17 15) = a (.wire 727 28) ∧ a (.virt 3193) = a (.wire 727 29) ∧ a (.wire 17 15) = a (.wire 727 30) ∧ a (.wire 17 15) = a (.wire 727 32) ∧ a (.virt 3194) = a (.wire 727 33) ∧ a (.wire 17 15) = a (.wire 727 34) ∧ a (.wire 17 15) = a (.wire 727 36) ∧ a (.virt 3195) = a (.wire 727 37) ∧ a (.wire 17 15) = a (.wire 727 38) ∧ a (.wire 17 15) = a (.wire 727 40) ∧ a (.virt 3196) = a (.wire 727 41) ∧ a (.wire 17 15) = a (.wire 727 42) ∧ a (.wire 17 15) = a (.wire 727 44) ∧ a (.virt 3197) = a (.wire 727 45) ∧ a (.wire 17 15) = a (.wire 727 46) ∧ a (.wire 17 15) = a (.wire 727 48) ∧ a (.virt 3198) = a (.wire 727 49) ∧ a (.wire 17 15) = a (.wire 727 50) ∧ a (.wire 17 15) = a (.wire 727 52) ∧ a (.virt 3199) = a (.wire 727 53) ∧ a (.wire 17 15) = a (.wire 727 54) ∧ a (.wire 17 15) = a (.wire 727 56) ∧ a (.virt 3200) = a (.wire 727 57) ∧ a (.wire 17 15) = a (.wire 727 58) ∧ a (.wire 17 15) = a (.wire 727 60) ∧ a (.virt 3201) = a (.wire 727 61) ∧ a (.wire 17 15) = a (.wire 727 62) ∧ a (.wire 17 51) = a (.wire 727 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1405, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1405, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1406 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 3370) = a (.wire 727 65) ∧ a (.wire 17 51) = a (.wire 727 66) ∧ a (.wire 17 51) = a (.wire 727 68) ∧ a (.virt 3371) = a (.wire 727 69) ∧ a (.wire 17 51) = a (.wire 727 70) ∧ a (.wire 17 51) = a (.wire 727 72) ∧ a (.virt 3372) = a (.wire 727 73) ∧ a (.wire 17 51) = a (.wire 727 74) ∧ a (.wire 17 51) = a (.wire 727 76) ∧ a (.virt 3373) = a (.wire 727 77) ∧ a (.wire 17 51) = a (.wire 727 78) ∧ a (.wire 17 51) = a (.wire 728 0) ∧ a (.virt 3374) = a (.wire 728 1) ∧ a (.wire 17 51) = a (.wire 728 2) ∧ a (.wire 17 51) = a (.wire 728 4) ∧ a (.virt 3375) = a (.wire 728 5) ∧ a (.wire 17 51) = a (.wire 728 6) ∧ a (.wire 17 51) = a (.wire 728 8) ∧ a (.virt 3376) = a (.wire 728 9) ∧ a (.wire 17 51) = a (.wire 728 10) ∧ a (.wire 17 51) = a (.wire 728 12) ∧ a (.virt 3377) = a (.wire 728 13) ∧ a (.wire 17 51) = a (.wire 728 14) ∧ a (.wire 17 51) = a (.wire 728 16) ∧ a (.virt 3378) = a (.wire 728 17) ∧ a (.wire 17 51) = a (.wire 728 18) ∧ a (.wire 17 51) = a (.wire 728 20) ∧ a (.virt 3379) = a (.wire 728 21) ∧ a (.wire 17 51) = a (.wire 728 22) ∧ a (.wire 17 51) = a (.wire 728 24) ∧ a (.virt 3380) = a (.wire 728 25) ∧ a (.wire 17 51) = a (.wire 728 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1406, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1406, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1407 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 17 51) = a (.wire 728 28) ∧ a (.virt 3381) = a (.wire 728 29) ∧ a (.wire 17 51) = a (.wire 728 30) ∧ a (.wire 17 51) = a (.wire 728 32) ∧ a (.virt 3382) = a (.wire 728 33) ∧ a (.wire 17 51) = a (.wire 728 34) ∧ a (.wire 17 51) = a (.wire 728 36) ∧ a (.virt 3383) = a (.wire 728 37) ∧ a (.wire 17 51) = a (.wire 728 38) ∧ a (.wire 17 51) = a (.wire 728 40) ∧ a (.virt 3384) = a (.wire 728 41) ∧ a (.wire 17 51) = a (.wire 728 42) ∧ a (.wire 17 51) = a (.wire 728 44) ∧ a (.virt 3385) = a (.wire 728 45) ∧ a (.wire 17 51) = a (.wire 728 46) ∧ a (.wire 17 51) = a (.wire 728 48) ∧ a (.virt 3386) = a (.wire 728 49) ∧ a (.wire 17 51) = a (.wire 728 50) ∧ a (.wire 17 51) = a (.wire 728 52) ∧ a (.virt 3387) = a (.wire 728 53) ∧ a (.wire 17 51) = a (.wire 728 54) ∧ a (.wire 17 51) = a (.wire 728 56) ∧ a (.virt 3388) = a (.wire 728 57) ∧ a (.wire 17 51) = a (.wire 728 58) ∧ a (.wire 17 51) = a (.wire 728 60) ∧ a (.virt 3389) = a (.wire 728 61) ∧ a (.wire 17 51) = a (.wire 728 62) ∧ a (.wire 17 51) = a (.wire 728 64) ∧ a (.virt 3390) = a (.wire 728 65) ∧ a (.wire 17 51) = a (.wire 728 66) ∧ a (.wire 17 51) = a (.wire 728 68) ∧ a (.virt 3391) = a (.wire 728 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1407, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1407, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1408 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 17 51) = a (.wire 728 70) ∧ a (.wire 17 51) = a (.wire 728 72) ∧ a (.virt 3392) = a (.wire 728 73) ∧ a (.wire 17 51) = a (.wire 728 74) ∧ a (.wire 17 51) = a (.wire 728 76) ∧ a (.virt 3393) = a (.wire 728 77) ∧ a (.wire 17 51) = a (.wire 728 78) ∧ a (.wire 17 51) = a (.wire 729 0) ∧ a (.virt 3394) = a (.wire 729 1) ∧ a (.wire 17 51) = a (.wire 729 2) ∧ a (.wire 17 51) = a (.wire 729 4) ∧ a (.virt 3395) = a (.wire 729 5) ∧ a (.wire 17 51) = a (.wire 729 6) ∧ a (.wire 17 51) = a (.wire 729 8) ∧ a (.virt 3396) = a (.wire 729 9) ∧ a (.wire 17 51) = a (.wire 729 10) ∧ a (.wire 17 51) = a (.wire 729 12) ∧ a (.virt 3397) = a (.wire 729 13) ∧ a (.wire 17 51) = a (.wire 729 14) ∧ a (.wire 17 51) = a (.wire 729 16) ∧ a (.virt 3398) = a (.wire 729 17) ∧ a (.wire 17 51) = a (.wire 729 18) ∧ a (.wire 17 51) = a (.wire 729 20) ∧ a (.virt 3399) = a (.wire 729 21) ∧ a (.wire 17 51) = a (.wire 729 22) ∧ a (.wire 17 51) = a (.wire 729 24) ∧ a (.virt 3400) = a (.wire 729 25) ∧ a (.wire 17 51) = a (.wire 729 26) ∧ a (.wire 17 51) = a (.wire 729 28) ∧ a (.virt 3401) = a (.wire 729 29) ∧ a (.wire 17 51) = a (.wire 729 30) ∧ a (.wire 19 7) = a (.wire 729 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1408, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1408, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1409 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 3570) = a (.wire 729 33) ∧ a (.wire 19 7) = a (.wire 729 34) ∧ a (.wire 19 7) = a (.wire 729 36) ∧ a (.virt 3571) = a (.wire 729 37) ∧ a (.wire 19 7) = a (.wire 729 38) ∧ a (.wire 19 7) = a (.wire 729 40) ∧ a (.virt 3572) = a (.wire 729 41) ∧ a (.wire 19 7) = a (.wire 729 42) ∧ a (.wire 19 7) = a (.wire 729 44) ∧ a (.virt 3573) = a (.wire 729 45) ∧ a (.wire 19 7) = a (.wire 729 46) ∧ a (.wire 19 7) = a (.wire 729 48) ∧ a (.virt 3574) = a (.wire 729 49) ∧ a (.wire 19 7) = a (.wire 729 50) ∧ a (.wire 19 7) = a (.wire 729 52) ∧ a (.virt 3575) = a (.wire 729 53) ∧ a (.wire 19 7) = a (.wire 729 54) ∧ a (.wire 19 7) = a (.wire 729 56) ∧ a (.virt 3576) = a (.wire 729 57) ∧ a (.wire 19 7) = a (.wire 729 58) ∧ a (.wire 19 7) = a (.wire 729 60) ∧ a (.virt 3577) = a (.wire 729 61) ∧ a (.wire 19 7) = a (.wire 729 62) ∧ a (.wire 19 7) = a (.wire 729 64) ∧ a (.virt 3578) = a (.wire 729 65) ∧ a (.wire 19 7) = a (.wire 729 66) ∧ a (.wire 19 7) = a (.wire 729 68) ∧ a (.virt 3579) = a (.wire 729 69) ∧ a (.wire 19 7) = a (.wire 729 70) ∧ a (.wire 19 7) = a (.wire 729 72) ∧ a (.virt 3580) = a (.wire 729 73) ∧ a (.wire 19 7) = a (.wire 729 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1409, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1409, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1410 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 19 7) = a (.wire 729 76) ∧ a (.virt 3581) = a (.wire 729 77) ∧ a (.wire 19 7) = a (.wire 729 78) ∧ a (.wire 19 7) = a (.wire 730 0) ∧ a (.virt 3582) = a (.wire 730 1) ∧ a (.wire 19 7) = a (.wire 730 2) ∧ a (.wire 19 7) = a (.wire 730 4) ∧ a (.virt 3583) = a (.wire 730 5) ∧ a (.wire 19 7) = a (.wire 730 6) ∧ a (.wire 19 7) = a (.wire 730 8) ∧ a (.virt 3584) = a (.wire 730 9) ∧ a (.wire 19 7) = a (.wire 730 10) ∧ a (.wire 19 7) = a (.wire 730 12) ∧ a (.virt 3585) = a (.wire 730 13) ∧ a (.wire 19 7) = a (.wire 730 14) ∧ a (.wire 19 7) = a (.wire 730 16) ∧ a (.virt 3586) = a (.wire 730 17) ∧ a (.wire 19 7) = a (.wire 730 18) ∧ a (.wire 19 7) = a (.wire 730 20) ∧ a (.virt 3587) = a (.wire 730 21) ∧ a (.wire 19 7) = a (.wire 730 22) ∧ a (.wire 19 7) = a (.wire 730 24) ∧ a (.virt 3588) = a (.wire 730 25) ∧ a (.wire 19 7) = a (.wire 730 26) ∧ a (.wire 19 7) = a (.wire 730 28) ∧ a (.virt 3589) = a (.wire 730 29) ∧ a (.wire 19 7) = a (.wire 730 30) ∧ a (.wire 19 7) = a (.wire 730 32) ∧ a (.virt 3590) = a (.wire 730 33) ∧ a (.wire 19 7) = a (.wire 730 34) ∧ a (.wire 19 7) = a (.wire 730 36) ∧ a (.virt 3591) = a (.wire 730 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1410, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1410, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1411 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 19 7) = a (.wire 730 38) ∧ a (.wire 19 7) = a (.wire 730 40) ∧ a (.virt 3592) = a (.wire 730 41) ∧ a (.wire 19 7) = a (.wire 730 42) ∧ a (.wire 19 7) = a (.wire 730 44) ∧ a (.virt 3593) = a (.wire 730 45) ∧ a (.wire 19 7) = a (.wire 730 46) ∧ a (.wire 19 7) = a (.wire 730 48) ∧ a (.virt 3594) = a (.wire 730 49) ∧ a (.wire 19 7) = a (.wire 730 50) ∧ a (.wire 19 7) = a (.wire 730 52) ∧ a (.virt 3595) = a (.wire 730 53) ∧ a (.wire 19 7) = a (.wire 730 54) ∧ a (.wire 19 7) = a (.wire 730 56) ∧ a (.virt 3596) = a (.wire 730 57) ∧ a (.wire 19 7) = a (.wire 730 58) ∧ a (.wire 19 7) = a (.wire 730 60) ∧ a (.virt 3597) = a (.wire 730 61) ∧ a (.wire 19 7) = a (.wire 730 62) ∧ a (.wire 19 7) = a (.wire 730 64) ∧ a (.virt 3598) = a (.wire 730 65) ∧ a (.wire 19 7) = a (.wire 730 66) ∧ a (.wire 19 7) = a (.wire 730 68) ∧ a (.virt 3599) = a (.wire 730 69) ∧ a (.wire 19 7) = a (.wire 730 70) ∧ a (.wire 19 7) = a (.wire 730 72) ∧ a (.virt 3600) = a (.wire 730 73) ∧ a (.wire 19 7) = a (.wire 730 74) ∧ a (.wire 19 7) = a (.wire 730 76) ∧ a (.virt 3601) = a (.wire 730 77) ∧ a (.wire 19 7) = a (.wire 730 78) ∧ a (.wire 19 43) = a (.wire 731 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1411, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1411, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1412 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 3770) = a (.wire 731 1) ∧ a (.wire 19 43) = a (.wire 731 2) ∧ a (.wire 19 43) = a (.wire 731 4) ∧ a (.virt 3771) = a (.wire 731 5) ∧ a (.wire 19 43) = a (.wire 731 6) ∧ a (.wire 19 43) = a (.wire 731 8) ∧ a (.virt 3772) = a (.wire 731 9) ∧ a (.wire 19 43) = a (.wire 731 10) ∧ a (.wire 19 43) = a (.wire 731 12) ∧ a (.virt 3773) = a (.wire 731 13) ∧ a (.wire 19 43) = a (.wire 731 14) ∧ a (.wire 19 43) = a (.wire 731 16) ∧ a (.virt 3774) = a (.wire 731 17) ∧ a (.wire 19 43) = a (.wire 731 18) ∧ a (.wire 19 43) = a (.wire 731 20) ∧ a (.virt 3775) = a (.wire 731 21) ∧ a (.wire 19 43) = a (.wire 731 22) ∧ a (.wire 19 43) = a (.wire 731 24) ∧ a (.virt 3776) = a (.wire 731 25) ∧ a (.wire 19 43) = a (.wire 731 26) ∧ a (.wire 19 43) = a (.wire 731 28) ∧ a (.virt 3777) = a (.wire 731 29) ∧ a (.wire 19 43) = a (.wire 731 30) ∧ a (.wire 19 43) = a (.wire 731 32) ∧ a (.virt 3778) = a (.wire 731 33) ∧ a (.wire 19 43) = a (.wire 731 34) ∧ a (.wire 19 43) = a (.wire 731 36) ∧ a (.virt 3779) = a (.wire 731 37) ∧ a (.wire 19 43) = a (.wire 731 38) ∧ a (.wire 19 43) = a (.wire 731 40) ∧ a (.virt 3780) = a (.wire 731 41) ∧ a (.wire 19 43) = a (.wire 731 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1412, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1412, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1413 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 19 43) = a (.wire 731 44) ∧ a (.virt 3781) = a (.wire 731 45) ∧ a (.wire 19 43) = a (.wire 731 46) ∧ a (.wire 19 43) = a (.wire 731 48) ∧ a (.virt 3782) = a (.wire 731 49) ∧ a (.wire 19 43) = a (.wire 731 50) ∧ a (.wire 19 43) = a (.wire 731 52) ∧ a (.virt 3783) = a (.wire 731 53) ∧ a (.wire 19 43) = a (.wire 731 54) ∧ a (.wire 19 43) = a (.wire 731 56) ∧ a (.virt 3784) = a (.wire 731 57) ∧ a (.wire 19 43) = a (.wire 731 58) ∧ a (.wire 19 43) = a (.wire 731 60) ∧ a (.virt 3785) = a (.wire 731 61) ∧ a (.wire 19 43) = a (.wire 731 62) ∧ a (.wire 19 43) = a (.wire 731 64) ∧ a (.virt 3786) = a (.wire 731 65) ∧ a (.wire 19 43) = a (.wire 731 66) ∧ a (.wire 19 43) = a (.wire 731 68) ∧ a (.virt 3787) = a (.wire 731 69) ∧ a (.wire 19 43) = a (.wire 731 70) ∧ a (.wire 19 43) = a (.wire 731 72) ∧ a (.virt 3788) = a (.wire 731 73) ∧ a (.wire 19 43) = a (.wire 731 74) ∧ a (.wire 19 43) = a (.wire 731 76) ∧ a (.virt 3789) = a (.wire 731 77) ∧ a (.wire 19 43) = a (.wire 731 78) ∧ a (.wire 19 43) = a (.wire 732 0) ∧ a (.virt 3790) = a (.wire 732 1) ∧ a (.wire 19 43) = a (.wire 732 2) ∧ a (.wire 19 43) = a (.wire 732 4) ∧ a (.virt 3791) = a (.wire 732 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1413, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1413, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1414 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 19 43) = a (.wire 732 6) ∧ a (.wire 19 43) = a (.wire 732 8) ∧ a (.virt 3792) = a (.wire 732 9) ∧ a (.wire 19 43) = a (.wire 732 10) ∧ a (.wire 19 43) = a (.wire 732 12) ∧ a (.virt 3793) = a (.wire 732 13) ∧ a (.wire 19 43) = a (.wire 732 14) ∧ a (.wire 19 43) = a (.wire 732 16) ∧ a (.virt 3794) = a (.wire 732 17) ∧ a (.wire 19 43) = a (.wire 732 18) ∧ a (.wire 19 43) = a (.wire 732 20) ∧ a (.virt 3795) = a (.wire 732 21) ∧ a (.wire 19 43) = a (.wire 732 22) ∧ a (.wire 19 43) = a (.wire 732 24) ∧ a (.virt 3796) = a (.wire 732 25) ∧ a (.wire 19 43) = a (.wire 732 26) ∧ a (.wire 19 43) = a (.wire 732 28) ∧ a (.virt 3797) = a (.wire 732 29) ∧ a (.wire 19 43) = a (.wire 732 30) ∧ a (.wire 19 43) = a (.wire 732 32) ∧ a (.virt 3798) = a (.wire 732 33) ∧ a (.wire 19 43) = a (.wire 732 34) ∧ a (.wire 19 43) = a (.wire 732 36) ∧ a (.virt 3799) = a (.wire 732 37) ∧ a (.wire 19 43) = a (.wire 732 38) ∧ a (.wire 19 43) = a (.wire 732 40) ∧ a (.virt 3800) = a (.wire 732 41) ∧ a (.wire 19 43) = a (.wire 732 42) ∧ a (.wire 19 43) = a (.wire 732 44) ∧ a (.virt 3801) = a (.wire 732 45) ∧ a (.wire 19 43) = a (.wire 732 46) ∧ a (.wire 19 79) = a (.wire 732 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1414, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1414, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1415 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 3970) = a (.wire 732 49) ∧ a (.wire 19 79) = a (.wire 732 50) ∧ a (.wire 19 79) = a (.wire 732 52) ∧ a (.virt 3971) = a (.wire 732 53) ∧ a (.wire 19 79) = a (.wire 732 54) ∧ a (.wire 19 79) = a (.wire 732 56) ∧ a (.virt 3972) = a (.wire 732 57) ∧ a (.wire 19 79) = a (.wire 732 58) ∧ a (.wire 19 79) = a (.wire 732 60) ∧ a (.virt 3973) = a (.wire 732 61) ∧ a (.wire 19 79) = a (.wire 732 62) ∧ a (.wire 19 79) = a (.wire 732 64) ∧ a (.virt 3974) = a (.wire 732 65) ∧ a (.wire 19 79) = a (.wire 732 66) ∧ a (.wire 19 79) = a (.wire 732 68) ∧ a (.virt 3975) = a (.wire 732 69) ∧ a (.wire 19 79) = a (.wire 732 70) ∧ a (.wire 19 79) = a (.wire 732 72) ∧ a (.virt 3976) = a (.wire 732 73) ∧ a (.wire 19 79) = a (.wire 732 74) ∧ a (.wire 19 79) = a (.wire 732 76) ∧ a (.virt 3977) = a (.wire 732 77) ∧ a (.wire 19 79) = a (.wire 732 78) ∧ a (.wire 19 79) = a (.wire 733 0) ∧ a (.virt 3978) = a (.wire 733 1) ∧ a (.wire 19 79) = a (.wire 733 2) ∧ a (.wire 19 79) = a (.wire 733 4) ∧ a (.virt 3979) = a (.wire 733 5) ∧ a (.wire 19 79) = a (.wire 733 6) ∧ a (.wire 19 79) = a (.wire 733 8) ∧ a (.virt 3980) = a (.wire 733 9) ∧ a (.wire 19 79) = a (.wire 733 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1415, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1415, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1416 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 19 79) = a (.wire 733 12) ∧ a (.virt 3981) = a (.wire 733 13) ∧ a (.wire 19 79) = a (.wire 733 14) ∧ a (.wire 19 79) = a (.wire 733 16) ∧ a (.virt 3982) = a (.wire 733 17) ∧ a (.wire 19 79) = a (.wire 733 18) ∧ a (.wire 19 79) = a (.wire 733 20) ∧ a (.virt 3983) = a (.wire 733 21) ∧ a (.wire 19 79) = a (.wire 733 22) ∧ a (.wire 19 79) = a (.wire 733 24) ∧ a (.virt 3984) = a (.wire 733 25) ∧ a (.wire 19 79) = a (.wire 733 26) ∧ a (.wire 19 79) = a (.wire 733 28) ∧ a (.virt 3985) = a (.wire 733 29) ∧ a (.wire 19 79) = a (.wire 733 30) ∧ a (.wire 19 79) = a (.wire 733 32) ∧ a (.virt 3986) = a (.wire 733 33) ∧ a (.wire 19 79) = a (.wire 733 34) ∧ a (.wire 19 79) = a (.wire 733 36) ∧ a (.virt 3987) = a (.wire 733 37) ∧ a (.wire 19 79) = a (.wire 733 38) ∧ a (.wire 19 79) = a (.wire 733 40) ∧ a (.virt 3988) = a (.wire 733 41) ∧ a (.wire 19 79) = a (.wire 733 42) ∧ a (.wire 19 79) = a (.wire 733 44) ∧ a (.virt 3989) = a (.wire 733 45) ∧ a (.wire 19 79) = a (.wire 733 46) ∧ a (.wire 19 79) = a (.wire 733 48) ∧ a (.virt 3990) = a (.wire 733 49) ∧ a (.wire 19 79) = a (.wire 733 50) ∧ a (.wire 19 79) = a (.wire 733 52) ∧ a (.virt 3991) = a (.wire 733 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1416, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1416, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1417 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 19 79) = a (.wire 733 54) ∧ a (.wire 19 79) = a (.wire 733 56) ∧ a (.virt 3992) = a (.wire 733 57) ∧ a (.wire 19 79) = a (.wire 733 58) ∧ a (.wire 19 79) = a (.wire 733 60) ∧ a (.virt 3993) = a (.wire 733 61) ∧ a (.wire 19 79) = a (.wire 733 62) ∧ a (.wire 19 79) = a (.wire 733 64) ∧ a (.virt 3994) = a (.wire 733 65) ∧ a (.wire 19 79) = a (.wire 733 66) ∧ a (.wire 19 79) = a (.wire 733 68) ∧ a (.virt 3995) = a (.wire 733 69) ∧ a (.wire 19 79) = a (.wire 733 70) ∧ a (.wire 19 79) = a (.wire 733 72) ∧ a (.virt 3996) = a (.wire 733 73) ∧ a (.wire 19 79) = a (.wire 733 74) ∧ a (.wire 19 79) = a (.wire 733 76) ∧ a (.virt 3997) = a (.wire 733 77) ∧ a (.wire 19 79) = a (.wire 733 78) ∧ a (.wire 19 79) = a (.wire 734 0) ∧ a (.virt 3998) = a (.wire 734 1) ∧ a (.wire 19 79) = a (.wire 734 2) ∧ a (.wire 19 79) = a (.wire 734 4) ∧ a (.virt 3999) = a (.wire 734 5) ∧ a (.wire 19 79) = a (.wire 734 6) ∧ a (.wire 19 79) = a (.wire 734 8) ∧ a (.virt 4000) = a (.wire 734 9) ∧ a (.wire 19 79) = a (.wire 734 10) ∧ a (.wire 19 79) = a (.wire 734 12) ∧ a (.virt 4001) = a (.wire 734 13) ∧ a (.wire 19 79) = a (.wire 734 14) ∧ a (.wire 21 35) = a (.wire 734 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1417, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1417, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1418 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 4170) = a (.wire 734 17) ∧ a (.wire 21 35) = a (.wire 734 18) ∧ a (.wire 21 35) = a (.wire 734 20) ∧ a (.virt 4171) = a (.wire 734 21) ∧ a (.wire 21 35) = a (.wire 734 22) ∧ a (.wire 21 35) = a (.wire 734 24) ∧ a (.virt 4172) = a (.wire 734 25) ∧ a (.wire 21 35) = a (.wire 734 26) ∧ a (.wire 21 35) = a (.wire 734 28) ∧ a (.virt 4173) = a (.wire 734 29) ∧ a (.wire 21 35) = a (.wire 734 30) ∧ a (.wire 21 35) = a (.wire 734 32) ∧ a (.virt 4174) = a (.wire 734 33) ∧ a (.wire 21 35) = a (.wire 734 34) ∧ a (.wire 21 35) = a (.wire 734 36) ∧ a (.virt 4175) = a (.wire 734 37) ∧ a (.wire 21 35) = a (.wire 734 38) ∧ a (.wire 21 35) = a (.wire 734 40) ∧ a (.virt 4176) = a (.wire 734 41) ∧ a (.wire 21 35) = a (.wire 734 42) ∧ a (.wire 21 35) = a (.wire 734 44) ∧ a (.virt 4177) = a (.wire 734 45) ∧ a (.wire 21 35) = a (.wire 734 46) ∧ a (.wire 21 35) = a (.wire 734 48) ∧ a (.virt 4178) = a (.wire 734 49) ∧ a (.wire 21 35) = a (.wire 734 50) ∧ a (.wire 21 35) = a (.wire 734 52) ∧ a (.virt 4179) = a (.wire 734 53) ∧ a (.wire 21 35) = a (.wire 734 54) ∧ a (.wire 21 35) = a (.wire 734 56) ∧ a (.virt 4180) = a (.wire 734 57) ∧ a (.wire 21 35) = a (.wire 734 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1418, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1418, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1419 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 21 35) = a (.wire 734 60) ∧ a (.virt 4181) = a (.wire 734 61) ∧ a (.wire 21 35) = a (.wire 734 62) ∧ a (.wire 21 35) = a (.wire 734 64) ∧ a (.virt 4182) = a (.wire 734 65) ∧ a (.wire 21 35) = a (.wire 734 66) ∧ a (.wire 21 35) = a (.wire 734 68) ∧ a (.virt 4183) = a (.wire 734 69) ∧ a (.wire 21 35) = a (.wire 734 70) ∧ a (.wire 21 35) = a (.wire 734 72) ∧ a (.virt 4184) = a (.wire 734 73) ∧ a (.wire 21 35) = a (.wire 734 74) ∧ a (.wire 21 35) = a (.wire 734 76) ∧ a (.virt 4185) = a (.wire 734 77) ∧ a (.wire 21 35) = a (.wire 734 78) ∧ a (.wire 21 35) = a (.wire 735 0) ∧ a (.virt 4186) = a (.wire 735 1) ∧ a (.wire 21 35) = a (.wire 735 2) ∧ a (.wire 21 35) = a (.wire 735 4) ∧ a (.virt 4187) = a (.wire 735 5) ∧ a (.wire 21 35) = a (.wire 735 6) ∧ a (.wire 21 35) = a (.wire 735 8) ∧ a (.virt 4188) = a (.wire 735 9) ∧ a (.wire 21 35) = a (.wire 735 10) ∧ a (.wire 21 35) = a (.wire 735 12) ∧ a (.virt 4189) = a (.wire 735 13) ∧ a (.wire 21 35) = a (.wire 735 14) ∧ a (.wire 21 35) = a (.wire 735 16) ∧ a (.virt 4190) = a (.wire 735 17) ∧ a (.wire 21 35) = a (.wire 735 18) ∧ a (.wire 21 35) = a (.wire 735 20) ∧ a (.virt 4191) = a (.wire 735 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1419, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1419, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1420 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 21 35) = a (.wire 735 22) ∧ a (.wire 21 35) = a (.wire 735 24) ∧ a (.virt 4192) = a (.wire 735 25) ∧ a (.wire 21 35) = a (.wire 735 26) ∧ a (.wire 21 35) = a (.wire 735 28) ∧ a (.virt 4193) = a (.wire 735 29) ∧ a (.wire 21 35) = a (.wire 735 30) ∧ a (.wire 21 35) = a (.wire 735 32) ∧ a (.virt 4194) = a (.wire 735 33) ∧ a (.wire 21 35) = a (.wire 735 34) ∧ a (.wire 21 35) = a (.wire 735 36) ∧ a (.virt 4195) = a (.wire 735 37) ∧ a (.wire 21 35) = a (.wire 735 38) ∧ a (.wire 21 35) = a (.wire 735 40) ∧ a (.virt 4196) = a (.wire 735 41) ∧ a (.wire 21 35) = a (.wire 735 42) ∧ a (.wire 21 35) = a (.wire 735 44) ∧ a (.virt 4197) = a (.wire 735 45) ∧ a (.wire 21 35) = a (.wire 735 46) ∧ a (.wire 21 35) = a (.wire 735 48) ∧ a (.virt 4198) = a (.wire 735 49) ∧ a (.wire 21 35) = a (.wire 735 50) ∧ a (.wire 21 35) = a (.wire 735 52) ∧ a (.virt 4199) = a (.wire 735 53) ∧ a (.wire 21 35) = a (.wire 735 54) ∧ a (.wire 21 35) = a (.wire 735 56) ∧ a (.virt 4200) = a (.wire 735 57) ∧ a (.wire 21 35) = a (.wire 735 58) ∧ a (.wire 21 35) = a (.wire 735 60) ∧ a (.virt 4201) = a (.wire 735 61) ∧ a (.wire 21 35) = a (.wire 735 62) ∧ a (.wire 21 71) = a (.wire 735 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1420, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1420, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1421 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 4370) = a (.wire 735 65) ∧ a (.wire 21 71) = a (.wire 735 66) ∧ a (.wire 21 71) = a (.wire 735 68) ∧ a (.virt 4371) = a (.wire 735 69) ∧ a (.wire 21 71) = a (.wire 735 70) ∧ a (.wire 21 71) = a (.wire 735 72) ∧ a (.virt 4372) = a (.wire 735 73) ∧ a (.wire 21 71) = a (.wire 735 74) ∧ a (.wire 21 71) = a (.wire 735 76) ∧ a (.virt 4373) = a (.wire 735 77) ∧ a (.wire 21 71) = a (.wire 735 78) ∧ a (.wire 21 71) = a (.wire 736 0) ∧ a (.virt 4374) = a (.wire 736 1) ∧ a (.wire 21 71) = a (.wire 736 2) ∧ a (.wire 21 71) = a (.wire 736 4) ∧ a (.virt 4375) = a (.wire 736 5) ∧ a (.wire 21 71) = a (.wire 736 6) ∧ a (.wire 21 71) = a (.wire 736 8) ∧ a (.virt 4376) = a (.wire 736 9) ∧ a (.wire 21 71) = a (.wire 736 10) ∧ a (.wire 21 71) = a (.wire 736 12) ∧ a (.virt 4377) = a (.wire 736 13) ∧ a (.wire 21 71) = a (.wire 736 14) ∧ a (.wire 21 71) = a (.wire 736 16) ∧ a (.virt 4378) = a (.wire 736 17) ∧ a (.wire 21 71) = a (.wire 736 18) ∧ a (.wire 21 71) = a (.wire 736 20) ∧ a (.virt 4379) = a (.wire 736 21) ∧ a (.wire 21 71) = a (.wire 736 22) ∧ a (.wire 21 71) = a (.wire 736 24) ∧ a (.virt 4380) = a (.wire 736 25) ∧ a (.wire 21 71) = a (.wire 736 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1421, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1421, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1422 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 21 71) = a (.wire 736 28) ∧ a (.virt 4381) = a (.wire 736 29) ∧ a (.wire 21 71) = a (.wire 736 30) ∧ a (.wire 21 71) = a (.wire 736 32) ∧ a (.virt 4382) = a (.wire 736 33) ∧ a (.wire 21 71) = a (.wire 736 34) ∧ a (.wire 21 71) = a (.wire 736 36) ∧ a (.virt 4383) = a (.wire 736 37) ∧ a (.wire 21 71) = a (.wire 736 38) ∧ a (.wire 21 71) = a (.wire 736 40) ∧ a (.virt 4384) = a (.wire 736 41) ∧ a (.wire 21 71) = a (.wire 736 42) ∧ a (.wire 21 71) = a (.wire 736 44) ∧ a (.virt 4385) = a (.wire 736 45) ∧ a (.wire 21 71) = a (.wire 736 46) ∧ a (.wire 21 71) = a (.wire 736 48) ∧ a (.virt 4386) = a (.wire 736 49) ∧ a (.wire 21 71) = a (.wire 736 50) ∧ a (.wire 21 71) = a (.wire 736 52) ∧ a (.virt 4387) = a (.wire 736 53) ∧ a (.wire 21 71) = a (.wire 736 54) ∧ a (.wire 21 71) = a (.wire 736 56) ∧ a (.virt 4388) = a (.wire 736 57) ∧ a (.wire 21 71) = a (.wire 736 58) ∧ a (.wire 21 71) = a (.wire 736 60) ∧ a (.virt 4389) = a (.wire 736 61) ∧ a (.wire 21 71) = a (.wire 736 62) ∧ a (.wire 21 71) = a (.wire 736 64) ∧ a (.virt 4390) = a (.wire 736 65) ∧ a (.wire 21 71) = a (.wire 736 66) ∧ a (.wire 21 71) = a (.wire 736 68) ∧ a (.virt 4391) = a (.wire 736 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1422, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1422, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1423 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 21 71) = a (.wire 736 70) ∧ a (.wire 21 71) = a (.wire 736 72) ∧ a (.virt 4392) = a (.wire 736 73) ∧ a (.wire 21 71) = a (.wire 736 74) ∧ a (.wire 21 71) = a (.wire 736 76) ∧ a (.virt 4393) = a (.wire 736 77) ∧ a (.wire 21 71) = a (.wire 736 78) ∧ a (.wire 21 71) = a (.wire 737 0) ∧ a (.virt 4394) = a (.wire 737 1) ∧ a (.wire 21 71) = a (.wire 737 2) ∧ a (.wire 21 71) = a (.wire 737 4) ∧ a (.virt 4395) = a (.wire 737 5) ∧ a (.wire 21 71) = a (.wire 737 6) ∧ a (.wire 21 71) = a (.wire 737 8) ∧ a (.virt 4396) = a (.wire 737 9) ∧ a (.wire 21 71) = a (.wire 737 10) ∧ a (.wire 21 71) = a (.wire 737 12) ∧ a (.virt 4397) = a (.wire 737 13) ∧ a (.wire 21 71) = a (.wire 737 14) ∧ a (.wire 21 71) = a (.wire 737 16) ∧ a (.virt 4398) = a (.wire 737 17) ∧ a (.wire 21 71) = a (.wire 737 18) ∧ a (.wire 21 71) = a (.wire 737 20) ∧ a (.virt 4399) = a (.wire 737 21) ∧ a (.wire 21 71) = a (.wire 737 22) ∧ a (.wire 21 71) = a (.wire 737 24) ∧ a (.virt 4400) = a (.wire 737 25) ∧ a (.wire 21 71) = a (.wire 737 26) ∧ a (.wire 21 71) = a (.wire 737 28) ∧ a (.virt 4401) = a (.wire 737 29) ∧ a (.wire 21 71) = a (.wire 737 30) ∧ a (.wire 23 27) = a (.wire 737 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1423, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1423, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1424 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 4570) = a (.wire 737 33) ∧ a (.wire 23 27) = a (.wire 737 34) ∧ a (.wire 23 27) = a (.wire 737 36) ∧ a (.virt 4571) = a (.wire 737 37) ∧ a (.wire 23 27) = a (.wire 737 38) ∧ a (.wire 23 27) = a (.wire 737 40) ∧ a (.virt 4572) = a (.wire 737 41) ∧ a (.wire 23 27) = a (.wire 737 42) ∧ a (.wire 23 27) = a (.wire 737 44) ∧ a (.virt 4573) = a (.wire 737 45) ∧ a (.wire 23 27) = a (.wire 737 46) ∧ a (.wire 23 27) = a (.wire 737 48) ∧ a (.virt 4574) = a (.wire 737 49) ∧ a (.wire 23 27) = a (.wire 737 50) ∧ a (.wire 23 27) = a (.wire 737 52) ∧ a (.virt 4575) = a (.wire 737 53) ∧ a (.wire 23 27) = a (.wire 737 54) ∧ a (.wire 23 27) = a (.wire 737 56) ∧ a (.virt 4576) = a (.wire 737 57) ∧ a (.wire 23 27) = a (.wire 737 58) ∧ a (.wire 23 27) = a (.wire 737 60) ∧ a (.virt 4577) = a (.wire 737 61) ∧ a (.wire 23 27) = a (.wire 737 62) ∧ a (.wire 23 27) = a (.wire 737 64) ∧ a (.virt 4578) = a (.wire 737 65) ∧ a (.wire 23 27) = a (.wire 737 66) ∧ a (.wire 23 27) = a (.wire 737 68) ∧ a (.virt 4579) = a (.wire 737 69) ∧ a (.wire 23 27) = a (.wire 737 70) ∧ a (.wire 23 27) = a (.wire 737 72) ∧ a (.virt 4580) = a (.wire 737 73) ∧ a (.wire 23 27) = a (.wire 737 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1424, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1424, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1425 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 23 27) = a (.wire 737 76) ∧ a (.virt 4581) = a (.wire 737 77) ∧ a (.wire 23 27) = a (.wire 737 78) ∧ a (.wire 23 27) = a (.wire 738 0) ∧ a (.virt 4582) = a (.wire 738 1) ∧ a (.wire 23 27) = a (.wire 738 2) ∧ a (.wire 23 27) = a (.wire 738 4) ∧ a (.virt 4583) = a (.wire 738 5) ∧ a (.wire 23 27) = a (.wire 738 6) ∧ a (.wire 23 27) = a (.wire 738 8) ∧ a (.virt 4584) = a (.wire 738 9) ∧ a (.wire 23 27) = a (.wire 738 10) ∧ a (.wire 23 27) = a (.wire 738 12) ∧ a (.virt 4585) = a (.wire 738 13) ∧ a (.wire 23 27) = a (.wire 738 14) ∧ a (.wire 23 27) = a (.wire 738 16) ∧ a (.virt 4586) = a (.wire 738 17) ∧ a (.wire 23 27) = a (.wire 738 18) ∧ a (.wire 23 27) = a (.wire 738 20) ∧ a (.virt 4587) = a (.wire 738 21) ∧ a (.wire 23 27) = a (.wire 738 22) ∧ a (.wire 23 27) = a (.wire 738 24) ∧ a (.virt 4588) = a (.wire 738 25) ∧ a (.wire 23 27) = a (.wire 738 26) ∧ a (.wire 23 27) = a (.wire 738 28) ∧ a (.virt 4589) = a (.wire 738 29) ∧ a (.wire 23 27) = a (.wire 738 30) ∧ a (.wire 23 27) = a (.wire 738 32) ∧ a (.virt 4590) = a (.wire 738 33) ∧ a (.wire 23 27) = a (.wire 738 34) ∧ a (.wire 23 27) = a (.wire 738 36) ∧ a (.virt 4591) = a (.wire 738 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1425, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1425, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1426 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 23 27) = a (.wire 738 38) ∧ a (.wire 23 27) = a (.wire 738 40) ∧ a (.virt 4592) = a (.wire 738 41) ∧ a (.wire 23 27) = a (.wire 738 42) ∧ a (.wire 23 27) = a (.wire 738 44) ∧ a (.virt 4593) = a (.wire 738 45) ∧ a (.wire 23 27) = a (.wire 738 46) ∧ a (.wire 23 27) = a (.wire 738 48) ∧ a (.virt 4594) = a (.wire 738 49) ∧ a (.wire 23 27) = a (.wire 738 50) ∧ a (.wire 23 27) = a (.wire 738 52) ∧ a (.virt 4595) = a (.wire 738 53) ∧ a (.wire 23 27) = a (.wire 738 54) ∧ a (.wire 23 27) = a (.wire 738 56) ∧ a (.virt 4596) = a (.wire 738 57) ∧ a (.wire 23 27) = a (.wire 738 58) ∧ a (.wire 23 27) = a (.wire 738 60) ∧ a (.virt 4597) = a (.wire 738 61) ∧ a (.wire 23 27) = a (.wire 738 62) ∧ a (.wire 23 27) = a (.wire 738 64) ∧ a (.virt 4598) = a (.wire 738 65) ∧ a (.wire 23 27) = a (.wire 738 66) ∧ a (.wire 23 27) = a (.wire 738 68) ∧ a (.virt 4599) = a (.wire 738 69) ∧ a (.wire 23 27) = a (.wire 738 70) ∧ a (.wire 23 27) = a (.wire 738 72) ∧ a (.virt 4600) = a (.wire 738 73) ∧ a (.wire 23 27) = a (.wire 738 74) ∧ a (.wire 23 27) = a (.wire 738 76) ∧ a (.virt 4601) = a (.wire 738 77) ∧ a (.wire 23 27) = a (.wire 738 78) ∧ a (.wire 23 63) = a (.wire 739 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1426, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1426, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1427 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 4770) = a (.wire 739 1) ∧ a (.wire 23 63) = a (.wire 739 2) ∧ a (.wire 23 63) = a (.wire 739 4) ∧ a (.virt 4771) = a (.wire 739 5) ∧ a (.wire 23 63) = a (.wire 739 6) ∧ a (.wire 23 63) = a (.wire 739 8) ∧ a (.virt 4772) = a (.wire 739 9) ∧ a (.wire 23 63) = a (.wire 739 10) ∧ a (.wire 23 63) = a (.wire 739 12) ∧ a (.virt 4773) = a (.wire 739 13) ∧ a (.wire 23 63) = a (.wire 739 14) ∧ a (.wire 23 63) = a (.wire 739 16) ∧ a (.virt 4774) = a (.wire 739 17) ∧ a (.wire 23 63) = a (.wire 739 18) ∧ a (.wire 23 63) = a (.wire 739 20) ∧ a (.virt 4775) = a (.wire 739 21) ∧ a (.wire 23 63) = a (.wire 739 22) ∧ a (.wire 23 63) = a (.wire 739 24) ∧ a (.virt 4776) = a (.wire 739 25) ∧ a (.wire 23 63) = a (.wire 739 26) ∧ a (.wire 23 63) = a (.wire 739 28) ∧ a (.virt 4777) = a (.wire 739 29) ∧ a (.wire 23 63) = a (.wire 739 30) ∧ a (.wire 23 63) = a (.wire 739 32) ∧ a (.virt 4778) = a (.wire 739 33) ∧ a (.wire 23 63) = a (.wire 739 34) ∧ a (.wire 23 63) = a (.wire 739 36) ∧ a (.virt 4779) = a (.wire 739 37) ∧ a (.wire 23 63) = a (.wire 739 38) ∧ a (.wire 23 63) = a (.wire 739 40) ∧ a (.virt 4780) = a (.wire 739 41) ∧ a (.wire 23 63) = a (.wire 739 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1427, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1427, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1428 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 23 63) = a (.wire 739 44) ∧ a (.virt 4781) = a (.wire 739 45) ∧ a (.wire 23 63) = a (.wire 739 46) ∧ a (.wire 23 63) = a (.wire 739 48) ∧ a (.virt 4782) = a (.wire 739 49) ∧ a (.wire 23 63) = a (.wire 739 50) ∧ a (.wire 23 63) = a (.wire 739 52) ∧ a (.virt 4783) = a (.wire 739 53) ∧ a (.wire 23 63) = a (.wire 739 54) ∧ a (.wire 23 63) = a (.wire 739 56) ∧ a (.virt 4784) = a (.wire 739 57) ∧ a (.wire 23 63) = a (.wire 739 58) ∧ a (.wire 23 63) = a (.wire 739 60) ∧ a (.virt 4785) = a (.wire 739 61) ∧ a (.wire 23 63) = a (.wire 739 62) ∧ a (.wire 23 63) = a (.wire 739 64) ∧ a (.virt 4786) = a (.wire 739 65) ∧ a (.wire 23 63) = a (.wire 739 66) ∧ a (.wire 23 63) = a (.wire 739 68) ∧ a (.virt 4787) = a (.wire 739 69) ∧ a (.wire 23 63) = a (.wire 739 70) ∧ a (.wire 23 63) = a (.wire 739 72) ∧ a (.virt 4788) = a (.wire 739 73) ∧ a (.wire 23 63) = a (.wire 739 74) ∧ a (.wire 23 63) = a (.wire 739 76) ∧ a (.virt 4789) = a (.wire 739 77) ∧ a (.wire 23 63) = a (.wire 739 78) ∧ a (.wire 23 63) = a (.wire 740 0) ∧ a (.virt 4790) = a (.wire 740 1) ∧ a (.wire 23 63) = a (.wire 740 2) ∧ a (.wire 23 63) = a (.wire 740 4) ∧ a (.virt 4791) = a (.wire 740 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1428, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1428, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1429 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 23 63) = a (.wire 740 6) ∧ a (.wire 23 63) = a (.wire 740 8) ∧ a (.virt 4792) = a (.wire 740 9) ∧ a (.wire 23 63) = a (.wire 740 10) ∧ a (.wire 23 63) = a (.wire 740 12) ∧ a (.virt 4793) = a (.wire 740 13) ∧ a (.wire 23 63) = a (.wire 740 14) ∧ a (.wire 23 63) = a (.wire 740 16) ∧ a (.virt 4794) = a (.wire 740 17) ∧ a (.wire 23 63) = a (.wire 740 18) ∧ a (.wire 23 63) = a (.wire 740 20) ∧ a (.virt 4795) = a (.wire 740 21) ∧ a (.wire 23 63) = a (.wire 740 22) ∧ a (.wire 23 63) = a (.wire 740 24) ∧ a (.virt 4796) = a (.wire 740 25) ∧ a (.wire 23 63) = a (.wire 740 26) ∧ a (.wire 23 63) = a (.wire 740 28) ∧ a (.virt 4797) = a (.wire 740 29) ∧ a (.wire 23 63) = a (.wire 740 30) ∧ a (.wire 23 63) = a (.wire 740 32) ∧ a (.virt 4798) = a (.wire 740 33) ∧ a (.wire 23 63) = a (.wire 740 34) ∧ a (.wire 23 63) = a (.wire 740 36) ∧ a (.virt 4799) = a (.wire 740 37) ∧ a (.wire 23 63) = a (.wire 740 38) ∧ a (.wire 23 63) = a (.wire 740 40) ∧ a (.virt 4800) = a (.wire 740 41) ∧ a (.wire 23 63) = a (.wire 740 42) ∧ a (.wire 23 63) = a (.wire 740 44) ∧ a (.virt 4801) = a (.wire 740 45) ∧ a (.wire 23 63) = a (.wire 740 46) ∧ a (.wire 26 19) = a (.wire 740 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1429, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1429, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1430 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 4970) = a (.wire 740 49) ∧ a (.wire 26 19) = a (.wire 740 50) ∧ a (.wire 26 19) = a (.wire 740 52) ∧ a (.virt 4971) = a (.wire 740 53) ∧ a (.wire 26 19) = a (.wire 740 54) ∧ a (.wire 26 19) = a (.wire 740 56) ∧ a (.virt 4972) = a (.wire 740 57) ∧ a (.wire 26 19) = a (.wire 740 58) ∧ a (.wire 26 19) = a (.wire 740 60) ∧ a (.virt 4973) = a (.wire 740 61) ∧ a (.wire 26 19) = a (.wire 740 62) ∧ a (.wire 26 19) = a (.wire 740 64) ∧ a (.virt 4974) = a (.wire 740 65) ∧ a (.wire 26 19) = a (.wire 740 66) ∧ a (.wire 26 19) = a (.wire 740 68) ∧ a (.virt 4975) = a (.wire 740 69) ∧ a (.wire 26 19) = a (.wire 740 70) ∧ a (.wire 26 19) = a (.wire 740 72) ∧ a (.virt 4976) = a (.wire 740 73) ∧ a (.wire 26 19) = a (.wire 740 74) ∧ a (.wire 26 19) = a (.wire 740 76) ∧ a (.virt 4977) = a (.wire 740 77) ∧ a (.wire 26 19) = a (.wire 740 78) ∧ a (.wire 26 19) = a (.wire 741 0) ∧ a (.virt 4978) = a (.wire 741 1) ∧ a (.wire 26 19) = a (.wire 741 2) ∧ a (.wire 26 19) = a (.wire 741 4) ∧ a (.virt 4979) = a (.wire 741 5) ∧ a (.wire 26 19) = a (.wire 741 6) ∧ a (.wire 26 19) = a (.wire 741 8) ∧ a (.virt 4980) = a (.wire 741 9) ∧ a (.wire 26 19) = a (.wire 741 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1430, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1430, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1431 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 26 19) = a (.wire 741 12) ∧ a (.virt 4981) = a (.wire 741 13) ∧ a (.wire 26 19) = a (.wire 741 14) ∧ a (.wire 26 19) = a (.wire 741 16) ∧ a (.virt 4982) = a (.wire 741 17) ∧ a (.wire 26 19) = a (.wire 741 18) ∧ a (.wire 26 19) = a (.wire 741 20) ∧ a (.virt 4983) = a (.wire 741 21) ∧ a (.wire 26 19) = a (.wire 741 22) ∧ a (.wire 26 19) = a (.wire 741 24) ∧ a (.virt 4984) = a (.wire 741 25) ∧ a (.wire 26 19) = a (.wire 741 26) ∧ a (.wire 26 19) = a (.wire 741 28) ∧ a (.virt 4985) = a (.wire 741 29) ∧ a (.wire 26 19) = a (.wire 741 30) ∧ a (.wire 26 19) = a (.wire 741 32) ∧ a (.virt 4986) = a (.wire 741 33) ∧ a (.wire 26 19) = a (.wire 741 34) ∧ a (.wire 26 19) = a (.wire 741 36) ∧ a (.virt 4987) = a (.wire 741 37) ∧ a (.wire 26 19) = a (.wire 741 38) ∧ a (.wire 26 19) = a (.wire 741 40) ∧ a (.virt 4988) = a (.wire 741 41) ∧ a (.wire 26 19) = a (.wire 741 42) ∧ a (.wire 26 19) = a (.wire 741 44) ∧ a (.virt 4989) = a (.wire 741 45) ∧ a (.wire 26 19) = a (.wire 741 46) ∧ a (.wire 26 19) = a (.wire 741 48) ∧ a (.virt 4990) = a (.wire 741 49) ∧ a (.wire 26 19) = a (.wire 741 50) ∧ a (.wire 26 19) = a (.wire 741 52) ∧ a (.virt 4991) = a (.wire 741 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1431, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1431, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1432 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 26 19) = a (.wire 741 54) ∧ a (.wire 26 19) = a (.wire 741 56) ∧ a (.virt 4992) = a (.wire 741 57) ∧ a (.wire 26 19) = a (.wire 741 58) ∧ a (.wire 26 19) = a (.wire 741 60) ∧ a (.virt 4993) = a (.wire 741 61) ∧ a (.wire 26 19) = a (.wire 741 62) ∧ a (.wire 26 19) = a (.wire 741 64) ∧ a (.virt 4994) = a (.wire 741 65) ∧ a (.wire 26 19) = a (.wire 741 66) ∧ a (.wire 26 19) = a (.wire 741 68) ∧ a (.virt 4995) = a (.wire 741 69) ∧ a (.wire 26 19) = a (.wire 741 70) ∧ a (.wire 26 19) = a (.wire 741 72) ∧ a (.virt 4996) = a (.wire 741 73) ∧ a (.wire 26 19) = a (.wire 741 74) ∧ a (.wire 26 19) = a (.wire 741 76) ∧ a (.virt 4997) = a (.wire 741 77) ∧ a (.wire 26 19) = a (.wire 741 78) ∧ a (.wire 26 19) = a (.wire 742 0) ∧ a (.virt 4998) = a (.wire 742 1) ∧ a (.wire 26 19) = a (.wire 742 2) ∧ a (.wire 26 19) = a (.wire 742 4) ∧ a (.virt 4999) = a (.wire 742 5) ∧ a (.wire 26 19) = a (.wire 742 6) ∧ a (.wire 26 19) = a (.wire 742 8) ∧ a (.virt 5000) = a (.wire 742 9) ∧ a (.wire 26 19) = a (.wire 742 10) ∧ a (.wire 26 19) = a (.wire 742 12) ∧ a (.virt 5001) = a (.wire 742 13) ∧ a (.wire 26 19) = a (.wire 742 14) ∧ a (.wire 26 55) = a (.wire 742 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1432, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1432, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1433 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 5170) = a (.wire 742 17) ∧ a (.wire 26 55) = a (.wire 742 18) ∧ a (.wire 26 55) = a (.wire 742 20) ∧ a (.virt 5171) = a (.wire 742 21) ∧ a (.wire 26 55) = a (.wire 742 22) ∧ a (.wire 26 55) = a (.wire 742 24) ∧ a (.virt 5172) = a (.wire 742 25) ∧ a (.wire 26 55) = a (.wire 742 26) ∧ a (.wire 26 55) = a (.wire 742 28) ∧ a (.virt 5173) = a (.wire 742 29) ∧ a (.wire 26 55) = a (.wire 742 30) ∧ a (.wire 26 55) = a (.wire 742 32) ∧ a (.virt 5174) = a (.wire 742 33) ∧ a (.wire 26 55) = a (.wire 742 34) ∧ a (.wire 26 55) = a (.wire 742 36) ∧ a (.virt 5175) = a (.wire 742 37) ∧ a (.wire 26 55) = a (.wire 742 38) ∧ a (.wire 26 55) = a (.wire 742 40) ∧ a (.virt 5176) = a (.wire 742 41) ∧ a (.wire 26 55) = a (.wire 742 42) ∧ a (.wire 26 55) = a (.wire 742 44) ∧ a (.virt 5177) = a (.wire 742 45) ∧ a (.wire 26 55) = a (.wire 742 46) ∧ a (.wire 26 55) = a (.wire 742 48) ∧ a (.virt 5178) = a (.wire 742 49) ∧ a (.wire 26 55) = a (.wire 742 50) ∧ a (.wire 26 55) = a (.wire 742 52) ∧ a (.virt 5179) = a (.wire 742 53) ∧ a (.wire 26 55) = a (.wire 742 54) ∧ a (.wire 26 55) = a (.wire 742 56) ∧ a (.virt 5180) = a (.wire 742 57) ∧ a (.wire 26 55) = a (.wire 742 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1433, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1433, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1434 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 26 55) = a (.wire 742 60) ∧ a (.virt 5181) = a (.wire 742 61) ∧ a (.wire 26 55) = a (.wire 742 62) ∧ a (.wire 26 55) = a (.wire 742 64) ∧ a (.virt 5182) = a (.wire 742 65) ∧ a (.wire 26 55) = a (.wire 742 66) ∧ a (.wire 26 55) = a (.wire 742 68) ∧ a (.virt 5183) = a (.wire 742 69) ∧ a (.wire 26 55) = a (.wire 742 70) ∧ a (.wire 26 55) = a (.wire 742 72) ∧ a (.virt 5184) = a (.wire 742 73) ∧ a (.wire 26 55) = a (.wire 742 74) ∧ a (.wire 26 55) = a (.wire 742 76) ∧ a (.virt 5185) = a (.wire 742 77) ∧ a (.wire 26 55) = a (.wire 742 78) ∧ a (.wire 26 55) = a (.wire 743 0) ∧ a (.virt 5186) = a (.wire 743 1) ∧ a (.wire 26 55) = a (.wire 743 2) ∧ a (.wire 26 55) = a (.wire 743 4) ∧ a (.virt 5187) = a (.wire 743 5) ∧ a (.wire 26 55) = a (.wire 743 6) ∧ a (.wire 26 55) = a (.wire 743 8) ∧ a (.virt 5188) = a (.wire 743 9) ∧ a (.wire 26 55) = a (.wire 743 10) ∧ a (.wire 26 55) = a (.wire 743 12) ∧ a (.virt 5189) = a (.wire 743 13) ∧ a (.wire 26 55) = a (.wire 743 14) ∧ a (.wire 26 55) = a (.wire 743 16) ∧ a (.virt 5190) = a (.wire 743 17) ∧ a (.wire 26 55) = a (.wire 743 18) ∧ a (.wire 26 55) = a (.wire 743 20) ∧ a (.virt 5191) = a (.wire 743 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1434, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1434, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1435 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 26 55) = a (.wire 743 22) ∧ a (.wire 26 55) = a (.wire 743 24) ∧ a (.virt 5192) = a (.wire 743 25) ∧ a (.wire 26 55) = a (.wire 743 26) ∧ a (.wire 26 55) = a (.wire 743 28) ∧ a (.virt 5193) = a (.wire 743 29) ∧ a (.wire 26 55) = a (.wire 743 30) ∧ a (.wire 26 55) = a (.wire 743 32) ∧ a (.virt 5194) = a (.wire 743 33) ∧ a (.wire 26 55) = a (.wire 743 34) ∧ a (.wire 26 55) = a (.wire 743 36) ∧ a (.virt 5195) = a (.wire 743 37) ∧ a (.wire 26 55) = a (.wire 743 38) ∧ a (.wire 26 55) = a (.wire 743 40) ∧ a (.virt 5196) = a (.wire 743 41) ∧ a (.wire 26 55) = a (.wire 743 42) ∧ a (.wire 26 55) = a (.wire 743 44) ∧ a (.virt 5197) = a (.wire 743 45) ∧ a (.wire 26 55) = a (.wire 743 46) ∧ a (.wire 26 55) = a (.wire 743 48) ∧ a (.virt 5198) = a (.wire 743 49) ∧ a (.wire 26 55) = a (.wire 743 50) ∧ a (.wire 26 55) = a (.wire 743 52) ∧ a (.virt 5199) = a (.wire 743 53) ∧ a (.wire 26 55) = a (.wire 743 54) ∧ a (.wire 26 55) = a (.wire 743 56) ∧ a (.virt 5200) = a (.wire 743 57) ∧ a (.wire 26 55) = a (.wire 743 58) ∧ a (.wire 26 55) = a (.wire 743 60) ∧ a (.virt 5201) = a (.wire 743 61) ∧ a (.wire 26 55) = a (.wire 743 62) ∧ a (.wire 28 11) = a (.wire 743 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1435, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1435, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1436 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 5370) = a (.wire 743 65) ∧ a (.wire 28 11) = a (.wire 743 66) ∧ a (.wire 28 11) = a (.wire 743 68) ∧ a (.virt 5371) = a (.wire 743 69) ∧ a (.wire 28 11) = a (.wire 743 70) ∧ a (.wire 28 11) = a (.wire 743 72) ∧ a (.virt 5372) = a (.wire 743 73) ∧ a (.wire 28 11) = a (.wire 743 74) ∧ a (.wire 28 11) = a (.wire 743 76) ∧ a (.virt 5373) = a (.wire 743 77) ∧ a (.wire 28 11) = a (.wire 743 78) ∧ a (.wire 28 11) = a (.wire 744 0) ∧ a (.virt 5374) = a (.wire 744 1) ∧ a (.wire 28 11) = a (.wire 744 2) ∧ a (.wire 28 11) = a (.wire 744 4) ∧ a (.virt 5375) = a (.wire 744 5) ∧ a (.wire 28 11) = a (.wire 744 6) ∧ a (.wire 28 11) = a (.wire 744 8) ∧ a (.virt 5376) = a (.wire 744 9) ∧ a (.wire 28 11) = a (.wire 744 10) ∧ a (.wire 28 11) = a (.wire 744 12) ∧ a (.virt 5377) = a (.wire 744 13) ∧ a (.wire 28 11) = a (.wire 744 14) ∧ a (.wire 28 11) = a (.wire 744 16) ∧ a (.virt 5378) = a (.wire 744 17) ∧ a (.wire 28 11) = a (.wire 744 18) ∧ a (.wire 28 11) = a (.wire 744 20) ∧ a (.virt 5379) = a (.wire 744 21) ∧ a (.wire 28 11) = a (.wire 744 22) ∧ a (.wire 28 11) = a (.wire 744 24) ∧ a (.virt 5380) = a (.wire 744 25) ∧ a (.wire 28 11) = a (.wire 744 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1436, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1436, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1437 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 28 11) = a (.wire 744 28) ∧ a (.virt 5381) = a (.wire 744 29) ∧ a (.wire 28 11) = a (.wire 744 30) ∧ a (.wire 28 11) = a (.wire 744 32) ∧ a (.virt 5382) = a (.wire 744 33) ∧ a (.wire 28 11) = a (.wire 744 34) ∧ a (.wire 28 11) = a (.wire 744 36) ∧ a (.virt 5383) = a (.wire 744 37) ∧ a (.wire 28 11) = a (.wire 744 38) ∧ a (.wire 28 11) = a (.wire 744 40) ∧ a (.virt 5384) = a (.wire 744 41) ∧ a (.wire 28 11) = a (.wire 744 42) ∧ a (.wire 28 11) = a (.wire 744 44) ∧ a (.virt 5385) = a (.wire 744 45) ∧ a (.wire 28 11) = a (.wire 744 46) ∧ a (.wire 28 11) = a (.wire 744 48) ∧ a (.virt 5386) = a (.wire 744 49) ∧ a (.wire 28 11) = a (.wire 744 50) ∧ a (.wire 28 11) = a (.wire 744 52) ∧ a (.virt 5387) = a (.wire 744 53) ∧ a (.wire 28 11) = a (.wire 744 54) ∧ a (.wire 28 11) = a (.wire 744 56) ∧ a (.virt 5388) = a (.wire 744 57) ∧ a (.wire 28 11) = a (.wire 744 58) ∧ a (.wire 28 11) = a (.wire 744 60) ∧ a (.virt 5389) = a (.wire 744 61) ∧ a (.wire 28 11) = a (.wire 744 62) ∧ a (.wire 28 11) = a (.wire 744 64) ∧ a (.virt 5390) = a (.wire 744 65) ∧ a (.wire 28 11) = a (.wire 744 66) ∧ a (.wire 28 11) = a (.wire 744 68) ∧ a (.virt 5391) = a (.wire 744 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1437, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1437, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1438 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 28 11) = a (.wire 744 70) ∧ a (.wire 28 11) = a (.wire 744 72) ∧ a (.virt 5392) = a (.wire 744 73) ∧ a (.wire 28 11) = a (.wire 744 74) ∧ a (.wire 28 11) = a (.wire 744 76) ∧ a (.virt 5393) = a (.wire 744 77) ∧ a (.wire 28 11) = a (.wire 744 78) ∧ a (.wire 28 11) = a (.wire 745 0) ∧ a (.virt 5394) = a (.wire 745 1) ∧ a (.wire 28 11) = a (.wire 745 2) ∧ a (.wire 28 11) = a (.wire 745 4) ∧ a (.virt 5395) = a (.wire 745 5) ∧ a (.wire 28 11) = a (.wire 745 6) ∧ a (.wire 28 11) = a (.wire 745 8) ∧ a (.virt 5396) = a (.wire 745 9) ∧ a (.wire 28 11) = a (.wire 745 10) ∧ a (.wire 28 11) = a (.wire 745 12) ∧ a (.virt 5397) = a (.wire 745 13) ∧ a (.wire 28 11) = a (.wire 745 14) ∧ a (.wire 28 11) = a (.wire 745 16) ∧ a (.virt 5398) = a (.wire 745 17) ∧ a (.wire 28 11) = a (.wire 745 18) ∧ a (.wire 28 11) = a (.wire 745 20) ∧ a (.virt 5399) = a (.wire 745 21) ∧ a (.wire 28 11) = a (.wire 745 22) ∧ a (.wire 28 11) = a (.wire 745 24) ∧ a (.virt 5400) = a (.wire 745 25) ∧ a (.wire 28 11) = a (.wire 745 26) ∧ a (.wire 28 11) = a (.wire 745 28) ∧ a (.virt 5401) = a (.wire 745 29) ∧ a (.wire 28 11) = a (.wire 745 30) ∧ a (.wire 28 47) = a (.wire 745 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1438, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1438, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1439 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 5570) = a (.wire 745 33) ∧ a (.wire 28 47) = a (.wire 745 34) ∧ a (.wire 28 47) = a (.wire 745 36) ∧ a (.virt 5571) = a (.wire 745 37) ∧ a (.wire 28 47) = a (.wire 745 38) ∧ a (.wire 28 47) = a (.wire 745 40) ∧ a (.virt 5572) = a (.wire 745 41) ∧ a (.wire 28 47) = a (.wire 745 42) ∧ a (.wire 28 47) = a (.wire 745 44) ∧ a (.virt 5573) = a (.wire 745 45) ∧ a (.wire 28 47) = a (.wire 745 46) ∧ a (.wire 28 47) = a (.wire 745 48) ∧ a (.virt 5574) = a (.wire 745 49) ∧ a (.wire 28 47) = a (.wire 745 50) ∧ a (.wire 28 47) = a (.wire 745 52) ∧ a (.virt 5575) = a (.wire 745 53) ∧ a (.wire 28 47) = a (.wire 745 54) ∧ a (.wire 28 47) = a (.wire 745 56) ∧ a (.virt 5576) = a (.wire 745 57) ∧ a (.wire 28 47) = a (.wire 745 58) ∧ a (.wire 28 47) = a (.wire 745 60) ∧ a (.virt 5577) = a (.wire 745 61) ∧ a (.wire 28 47) = a (.wire 745 62) ∧ a (.wire 28 47) = a (.wire 745 64) ∧ a (.virt 5578) = a (.wire 745 65) ∧ a (.wire 28 47) = a (.wire 745 66) ∧ a (.wire 28 47) = a (.wire 745 68) ∧ a (.virt 5579) = a (.wire 745 69) ∧ a (.wire 28 47) = a (.wire 745 70) ∧ a (.wire 28 47) = a (.wire 745 72) ∧ a (.virt 5580) = a (.wire 745 73) ∧ a (.wire 28 47) = a (.wire 745 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1439, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1439, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1440 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 28 47) = a (.wire 745 76) ∧ a (.virt 5581) = a (.wire 745 77) ∧ a (.wire 28 47) = a (.wire 745 78) ∧ a (.wire 28 47) = a (.wire 746 0) ∧ a (.virt 5582) = a (.wire 746 1) ∧ a (.wire 28 47) = a (.wire 746 2) ∧ a (.wire 28 47) = a (.wire 746 4) ∧ a (.virt 5583) = a (.wire 746 5) ∧ a (.wire 28 47) = a (.wire 746 6) ∧ a (.wire 28 47) = a (.wire 746 8) ∧ a (.virt 5584) = a (.wire 746 9) ∧ a (.wire 28 47) = a (.wire 746 10) ∧ a (.wire 28 47) = a (.wire 746 12) ∧ a (.virt 5585) = a (.wire 746 13) ∧ a (.wire 28 47) = a (.wire 746 14) ∧ a (.wire 28 47) = a (.wire 746 16) ∧ a (.virt 5586) = a (.wire 746 17) ∧ a (.wire 28 47) = a (.wire 746 18) ∧ a (.wire 28 47) = a (.wire 746 20) ∧ a (.virt 5587) = a (.wire 746 21) ∧ a (.wire 28 47) = a (.wire 746 22) ∧ a (.wire 28 47) = a (.wire 746 24) ∧ a (.virt 5588) = a (.wire 746 25) ∧ a (.wire 28 47) = a (.wire 746 26) ∧ a (.wire 28 47) = a (.wire 746 28) ∧ a (.virt 5589) = a (.wire 746 29) ∧ a (.wire 28 47) = a (.wire 746 30) ∧ a (.wire 28 47) = a (.wire 746 32) ∧ a (.virt 5590) = a (.wire 746 33) ∧ a (.wire 28 47) = a (.wire 746 34) ∧ a (.wire 28 47) = a (.wire 746 36) ∧ a (.virt 5591) = a (.wire 746 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1440, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1440, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1441 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 28 47) = a (.wire 746 38) ∧ a (.wire 28 47) = a (.wire 746 40) ∧ a (.virt 5592) = a (.wire 746 41) ∧ a (.wire 28 47) = a (.wire 746 42) ∧ a (.wire 28 47) = a (.wire 746 44) ∧ a (.virt 5593) = a (.wire 746 45) ∧ a (.wire 28 47) = a (.wire 746 46) ∧ a (.wire 28 47) = a (.wire 746 48) ∧ a (.virt 5594) = a (.wire 746 49) ∧ a (.wire 28 47) = a (.wire 746 50) ∧ a (.wire 28 47) = a (.wire 746 52) ∧ a (.virt 5595) = a (.wire 746 53) ∧ a (.wire 28 47) = a (.wire 746 54) ∧ a (.wire 28 47) = a (.wire 746 56) ∧ a (.virt 5596) = a (.wire 746 57) ∧ a (.wire 28 47) = a (.wire 746 58) ∧ a (.wire 28 47) = a (.wire 746 60) ∧ a (.virt 5597) = a (.wire 746 61) ∧ a (.wire 28 47) = a (.wire 746 62) ∧ a (.wire 28 47) = a (.wire 746 64) ∧ a (.virt 5598) = a (.wire 746 65) ∧ a (.wire 28 47) = a (.wire 746 66) ∧ a (.wire 28 47) = a (.wire 746 68) ∧ a (.virt 5599) = a (.wire 746 69) ∧ a (.wire 28 47) = a (.wire 746 70) ∧ a (.wire 28 47) = a (.wire 746 72) ∧ a (.virt 5600) = a (.wire 746 73) ∧ a (.wire 28 47) = a (.wire 746 74) ∧ a (.wire 28 47) = a (.wire 746 76) ∧ a (.virt 5601) = a (.wire 746 77) ∧ a (.wire 28 47) = a (.wire 746 78) ∧ a (.wire 30 3) = a (.wire 747 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1441, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1441, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1442 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 5770) = a (.wire 747 1) ∧ a (.wire 30 3) = a (.wire 747 2) ∧ a (.wire 30 3) = a (.wire 747 4) ∧ a (.virt 5771) = a (.wire 747 5) ∧ a (.wire 30 3) = a (.wire 747 6) ∧ a (.wire 30 3) = a (.wire 747 8) ∧ a (.virt 5772) = a (.wire 747 9) ∧ a (.wire 30 3) = a (.wire 747 10) ∧ a (.wire 30 3) = a (.wire 747 12) ∧ a (.virt 5773) = a (.wire 747 13) ∧ a (.wire 30 3) = a (.wire 747 14) ∧ a (.wire 30 3) = a (.wire 747 16) ∧ a (.virt 5774) = a (.wire 747 17) ∧ a (.wire 30 3) = a (.wire 747 18) ∧ a (.wire 30 3) = a (.wire 747 20) ∧ a (.virt 5775) = a (.wire 747 21) ∧ a (.wire 30 3) = a (.wire 747 22) ∧ a (.wire 30 3) = a (.wire 747 24) ∧ a (.virt 5776) = a (.wire 747 25) ∧ a (.wire 30 3) = a (.wire 747 26) ∧ a (.wire 30 3) = a (.wire 747 28) ∧ a (.virt 5777) = a (.wire 747 29) ∧ a (.wire 30 3) = a (.wire 747 30) ∧ a (.wire 30 3) = a (.wire 747 32) ∧ a (.virt 5778) = a (.wire 747 33) ∧ a (.wire 30 3) = a (.wire 747 34) ∧ a (.wire 30 3) = a (.wire 747 36) ∧ a (.virt 5779) = a (.wire 747 37) ∧ a (.wire 30 3) = a (.wire 747 38) ∧ a (.wire 30 3) = a (.wire 747 40) ∧ a (.virt 5780) = a (.wire 747 41) ∧ a (.wire 30 3) = a (.wire 747 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1442, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1442, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1443 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 30 3) = a (.wire 747 44) ∧ a (.virt 5781) = a (.wire 747 45) ∧ a (.wire 30 3) = a (.wire 747 46) ∧ a (.wire 30 3) = a (.wire 747 48) ∧ a (.virt 5782) = a (.wire 747 49) ∧ a (.wire 30 3) = a (.wire 747 50) ∧ a (.wire 30 3) = a (.wire 747 52) ∧ a (.virt 5783) = a (.wire 747 53) ∧ a (.wire 30 3) = a (.wire 747 54) ∧ a (.wire 30 3) = a (.wire 747 56) ∧ a (.virt 5784) = a (.wire 747 57) ∧ a (.wire 30 3) = a (.wire 747 58) ∧ a (.wire 30 3) = a (.wire 747 60) ∧ a (.virt 5785) = a (.wire 747 61) ∧ a (.wire 30 3) = a (.wire 747 62) ∧ a (.wire 30 3) = a (.wire 747 64) ∧ a (.virt 5786) = a (.wire 747 65) ∧ a (.wire 30 3) = a (.wire 747 66) ∧ a (.wire 30 3) = a (.wire 747 68) ∧ a (.virt 5787) = a (.wire 747 69) ∧ a (.wire 30 3) = a (.wire 747 70) ∧ a (.wire 30 3) = a (.wire 747 72) ∧ a (.virt 5788) = a (.wire 747 73) ∧ a (.wire 30 3) = a (.wire 747 74) ∧ a (.wire 30 3) = a (.wire 747 76) ∧ a (.virt 5789) = a (.wire 747 77) ∧ a (.wire 30 3) = a (.wire 747 78) ∧ a (.wire 30 3) = a (.wire 748 0) ∧ a (.virt 5790) = a (.wire 748 1) ∧ a (.wire 30 3) = a (.wire 748 2) ∧ a (.wire 30 3) = a (.wire 748 4) ∧ a (.virt 5791) = a (.wire 748 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1443, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1443, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1444 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 30 3) = a (.wire 748 6) ∧ a (.wire 30 3) = a (.wire 748 8) ∧ a (.virt 5792) = a (.wire 748 9) ∧ a (.wire 30 3) = a (.wire 748 10) ∧ a (.wire 30 3) = a (.wire 748 12) ∧ a (.virt 5793) = a (.wire 748 13) ∧ a (.wire 30 3) = a (.wire 748 14) ∧ a (.wire 30 3) = a (.wire 748 16) ∧ a (.virt 5794) = a (.wire 748 17) ∧ a (.wire 30 3) = a (.wire 748 18) ∧ a (.wire 30 3) = a (.wire 748 20) ∧ a (.virt 5795) = a (.wire 748 21) ∧ a (.wire 30 3) = a (.wire 748 22) ∧ a (.wire 30 3) = a (.wire 748 24) ∧ a (.virt 5796) = a (.wire 748 25) ∧ a (.wire 30 3) = a (.wire 748 26) ∧ a (.wire 30 3) = a (.wire 748 28) ∧ a (.virt 5797) = a (.wire 748 29) ∧ a (.wire 30 3) = a (.wire 748 30) ∧ a (.wire 30 3) = a (.wire 748 32) ∧ a (.virt 5798) = a (.wire 748 33) ∧ a (.wire 30 3) = a (.wire 748 34) ∧ a (.wire 30 3) = a (.wire 748 36) ∧ a (.virt 5799) = a (.wire 748 37) ∧ a (.wire 30 3) = a (.wire 748 38) ∧ a (.wire 30 3) = a (.wire 748 40) ∧ a (.virt 5800) = a (.wire 748 41) ∧ a (.wire 30 3) = a (.wire 748 42) ∧ a (.wire 30 3) = a (.wire 748 44) ∧ a (.virt 5801) = a (.wire 748 45) ∧ a (.wire 30 3) = a (.wire 748 46) ∧ a (.wire 30 39) = a (.wire 748 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1444, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1444, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1445 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 5970) = a (.wire 748 49) ∧ a (.wire 30 39) = a (.wire 748 50) ∧ a (.wire 30 39) = a (.wire 748 52) ∧ a (.virt 5971) = a (.wire 748 53) ∧ a (.wire 30 39) = a (.wire 748 54) ∧ a (.wire 30 39) = a (.wire 748 56) ∧ a (.virt 5972) = a (.wire 748 57) ∧ a (.wire 30 39) = a (.wire 748 58) ∧ a (.wire 30 39) = a (.wire 748 60) ∧ a (.virt 5973) = a (.wire 748 61) ∧ a (.wire 30 39) = a (.wire 748 62) ∧ a (.wire 30 39) = a (.wire 748 64) ∧ a (.virt 5974) = a (.wire 748 65) ∧ a (.wire 30 39) = a (.wire 748 66) ∧ a (.wire 30 39) = a (.wire 748 68) ∧ a (.virt 5975) = a (.wire 748 69) ∧ a (.wire 30 39) = a (.wire 748 70) ∧ a (.wire 30 39) = a (.wire 748 72) ∧ a (.virt 5976) = a (.wire 748 73) ∧ a (.wire 30 39) = a (.wire 748 74) ∧ a (.wire 30 39) = a (.wire 748 76) ∧ a (.virt 5977) = a (.wire 748 77) ∧ a (.wire 30 39) = a (.wire 748 78) ∧ a (.wire 30 39) = a (.wire 749 0) ∧ a (.virt 5978) = a (.wire 749 1) ∧ a (.wire 30 39) = a (.wire 749 2) ∧ a (.wire 30 39) = a (.wire 749 4) ∧ a (.virt 5979) = a (.wire 749 5) ∧ a (.wire 30 39) = a (.wire 749 6) ∧ a (.wire 30 39) = a (.wire 749 8) ∧ a (.virt 5980) = a (.wire 749 9) ∧ a (.wire 30 39) = a (.wire 749 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1445, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1445, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1446 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 30 39) = a (.wire 749 12) ∧ a (.virt 5981) = a (.wire 749 13) ∧ a (.wire 30 39) = a (.wire 749 14) ∧ a (.wire 30 39) = a (.wire 749 16) ∧ a (.virt 5982) = a (.wire 749 17) ∧ a (.wire 30 39) = a (.wire 749 18) ∧ a (.wire 30 39) = a (.wire 749 20) ∧ a (.virt 5983) = a (.wire 749 21) ∧ a (.wire 30 39) = a (.wire 749 22) ∧ a (.wire 30 39) = a (.wire 749 24) ∧ a (.virt 5984) = a (.wire 749 25) ∧ a (.wire 30 39) = a (.wire 749 26) ∧ a (.wire 30 39) = a (.wire 749 28) ∧ a (.virt 5985) = a (.wire 749 29) ∧ a (.wire 30 39) = a (.wire 749 30) ∧ a (.wire 30 39) = a (.wire 749 32) ∧ a (.virt 5986) = a (.wire 749 33) ∧ a (.wire 30 39) = a (.wire 749 34) ∧ a (.wire 30 39) = a (.wire 749 36) ∧ a (.virt 5987) = a (.wire 749 37) ∧ a (.wire 30 39) = a (.wire 749 38) ∧ a (.wire 30 39) = a (.wire 749 40) ∧ a (.virt 5988) = a (.wire 749 41) ∧ a (.wire 30 39) = a (.wire 749 42) ∧ a (.wire 30 39) = a (.wire 749 44) ∧ a (.virt 5989) = a (.wire 749 45) ∧ a (.wire 30 39) = a (.wire 749 46) ∧ a (.wire 30 39) = a (.wire 749 48) ∧ a (.virt 5990) = a (.wire 749 49) ∧ a (.wire 30 39) = a (.wire 749 50) ∧ a (.wire 30 39) = a (.wire 749 52) ∧ a (.virt 5991) = a (.wire 749 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1446, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1446, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1447 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 30 39) = a (.wire 749 54) ∧ a (.wire 30 39) = a (.wire 749 56) ∧ a (.virt 5992) = a (.wire 749 57) ∧ a (.wire 30 39) = a (.wire 749 58) ∧ a (.wire 30 39) = a (.wire 749 60) ∧ a (.virt 5993) = a (.wire 749 61) ∧ a (.wire 30 39) = a (.wire 749 62) ∧ a (.wire 30 39) = a (.wire 749 64) ∧ a (.virt 5994) = a (.wire 749 65) ∧ a (.wire 30 39) = a (.wire 749 66) ∧ a (.wire 30 39) = a (.wire 749 68) ∧ a (.virt 5995) = a (.wire 749 69) ∧ a (.wire 30 39) = a (.wire 749 70) ∧ a (.wire 30 39) = a (.wire 749 72) ∧ a (.virt 5996) = a (.wire 749 73) ∧ a (.wire 30 39) = a (.wire 749 74) ∧ a (.wire 30 39) = a (.wire 749 76) ∧ a (.virt 5997) = a (.wire 749 77) ∧ a (.wire 30 39) = a (.wire 749 78) ∧ a (.wire 30 39) = a (.wire 750 0) ∧ a (.virt 5998) = a (.wire 750 1) ∧ a (.wire 30 39) = a (.wire 750 2) ∧ a (.wire 30 39) = a (.wire 750 4) ∧ a (.virt 5999) = a (.wire 750 5) ∧ a (.wire 30 39) = a (.wire 750 6) ∧ a (.wire 30 39) = a (.wire 750 8) ∧ a (.virt 6000) = a (.wire 750 9) ∧ a (.wire 30 39) = a (.wire 750 10) ∧ a (.wire 30 39) = a (.wire 750 12) ∧ a (.virt 6001) = a (.wire 750 13) ∧ a (.wire 30 39) = a (.wire 750 14) ∧ a (.wire 30 75) = a (.wire 750 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1447, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1447, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1448 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 6170) = a (.wire 750 17) ∧ a (.wire 30 75) = a (.wire 750 18) ∧ a (.wire 30 75) = a (.wire 750 20) ∧ a (.virt 6171) = a (.wire 750 21) ∧ a (.wire 30 75) = a (.wire 750 22) ∧ a (.wire 30 75) = a (.wire 750 24) ∧ a (.virt 6172) = a (.wire 750 25) ∧ a (.wire 30 75) = a (.wire 750 26) ∧ a (.wire 30 75) = a (.wire 750 28) ∧ a (.virt 6173) = a (.wire 750 29) ∧ a (.wire 30 75) = a (.wire 750 30) ∧ a (.wire 30 75) = a (.wire 750 32) ∧ a (.virt 6174) = a (.wire 750 33) ∧ a (.wire 30 75) = a (.wire 750 34) ∧ a (.wire 30 75) = a (.wire 750 36) ∧ a (.virt 6175) = a (.wire 750 37) ∧ a (.wire 30 75) = a (.wire 750 38) ∧ a (.wire 30 75) = a (.wire 750 40) ∧ a (.virt 6176) = a (.wire 750 41) ∧ a (.wire 30 75) = a (.wire 750 42) ∧ a (.wire 30 75) = a (.wire 750 44) ∧ a (.virt 6177) = a (.wire 750 45) ∧ a (.wire 30 75) = a (.wire 750 46) ∧ a (.wire 30 75) = a (.wire 750 48) ∧ a (.virt 6178) = a (.wire 750 49) ∧ a (.wire 30 75) = a (.wire 750 50) ∧ a (.wire 30 75) = a (.wire 750 52) ∧ a (.virt 6179) = a (.wire 750 53) ∧ a (.wire 30 75) = a (.wire 750 54) ∧ a (.wire 30 75) = a (.wire 750 56) ∧ a (.virt 6180) = a (.wire 750 57) ∧ a (.wire 30 75) = a (.wire 750 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1448, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1448, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1449 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 30 75) = a (.wire 750 60) ∧ a (.virt 6181) = a (.wire 750 61) ∧ a (.wire 30 75) = a (.wire 750 62) ∧ a (.wire 30 75) = a (.wire 750 64) ∧ a (.virt 6182) = a (.wire 750 65) ∧ a (.wire 30 75) = a (.wire 750 66) ∧ a (.wire 30 75) = a (.wire 750 68) ∧ a (.virt 6183) = a (.wire 750 69) ∧ a (.wire 30 75) = a (.wire 750 70) ∧ a (.wire 30 75) = a (.wire 750 72) ∧ a (.virt 6184) = a (.wire 750 73) ∧ a (.wire 30 75) = a (.wire 750 74) ∧ a (.wire 30 75) = a (.wire 750 76) ∧ a (.virt 6185) = a (.wire 750 77) ∧ a (.wire 30 75) = a (.wire 750 78) ∧ a (.wire 30 75) = a (.wire 751 0) ∧ a (.virt 6186) = a (.wire 751 1) ∧ a (.wire 30 75) = a (.wire 751 2) ∧ a (.wire 30 75) = a (.wire 751 4) ∧ a (.virt 6187) = a (.wire 751 5) ∧ a (.wire 30 75) = a (.wire 751 6) ∧ a (.wire 30 75) = a (.wire 751 8) ∧ a (.virt 6188) = a (.wire 751 9) ∧ a (.wire 30 75) = a (.wire 751 10) ∧ a (.wire 30 75) = a (.wire 751 12) ∧ a (.virt 6189) = a (.wire 751 13) ∧ a (.wire 30 75) = a (.wire 751 14) ∧ a (.wire 30 75) = a (.wire 751 16) ∧ a (.virt 6190) = a (.wire 751 17) ∧ a (.wire 30 75) = a (.wire 751 18) ∧ a (.wire 30 75) = a (.wire 751 20) ∧ a (.virt 6191) = a (.wire 751 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1449, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1449, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1450 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 30 75) = a (.wire 751 22) ∧ a (.wire 30 75) = a (.wire 751 24) ∧ a (.virt 6192) = a (.wire 751 25) ∧ a (.wire 30 75) = a (.wire 751 26) ∧ a (.wire 30 75) = a (.wire 751 28) ∧ a (.virt 6193) = a (.wire 751 29) ∧ a (.wire 30 75) = a (.wire 751 30) ∧ a (.wire 30 75) = a (.wire 751 32) ∧ a (.virt 6194) = a (.wire 751 33) ∧ a (.wire 30 75) = a (.wire 751 34) ∧ a (.wire 30 75) = a (.wire 751 36) ∧ a (.virt 6195) = a (.wire 751 37) ∧ a (.wire 30 75) = a (.wire 751 38) ∧ a (.wire 30 75) = a (.wire 751 40) ∧ a (.virt 6196) = a (.wire 751 41) ∧ a (.wire 30 75) = a (.wire 751 42) ∧ a (.wire 30 75) = a (.wire 751 44) ∧ a (.virt 6197) = a (.wire 751 45) ∧ a (.wire 30 75) = a (.wire 751 46) ∧ a (.wire 30 75) = a (.wire 751 48) ∧ a (.virt 6198) = a (.wire 751 49) ∧ a (.wire 30 75) = a (.wire 751 50) ∧ a (.wire 30 75) = a (.wire 751 52) ∧ a (.virt 6199) = a (.wire 751 53) ∧ a (.wire 30 75) = a (.wire 751 54) ∧ a (.wire 30 75) = a (.wire 751 56) ∧ a (.virt 6200) = a (.wire 751 57) ∧ a (.wire 30 75) = a (.wire 751 58) ∧ a (.wire 30 75) = a (.wire 751 60) ∧ a (.virt 6201) = a (.wire 751 61) ∧ a (.wire 30 75) = a (.wire 751 62) ∧ a (.wire 32 31) = a (.wire 751 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1450, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1450, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1451 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 6370) = a (.wire 751 65) ∧ a (.wire 32 31) = a (.wire 751 66) ∧ a (.wire 32 31) = a (.wire 751 68) ∧ a (.virt 6371) = a (.wire 751 69) ∧ a (.wire 32 31) = a (.wire 751 70) ∧ a (.wire 32 31) = a (.wire 751 72) ∧ a (.virt 6372) = a (.wire 751 73) ∧ a (.wire 32 31) = a (.wire 751 74) ∧ a (.wire 32 31) = a (.wire 751 76) ∧ a (.virt 6373) = a (.wire 751 77) ∧ a (.wire 32 31) = a (.wire 751 78) ∧ a (.wire 32 31) = a (.wire 752 0) ∧ a (.virt 6374) = a (.wire 752 1) ∧ a (.wire 32 31) = a (.wire 752 2) ∧ a (.wire 32 31) = a (.wire 752 4) ∧ a (.virt 6375) = a (.wire 752 5) ∧ a (.wire 32 31) = a (.wire 752 6) ∧ a (.wire 32 31) = a (.wire 752 8) ∧ a (.virt 6376) = a (.wire 752 9) ∧ a (.wire 32 31) = a (.wire 752 10) ∧ a (.wire 32 31) = a (.wire 752 12) ∧ a (.virt 6377) = a (.wire 752 13) ∧ a (.wire 32 31) = a (.wire 752 14) ∧ a (.wire 32 31) = a (.wire 752 16) ∧ a (.virt 6378) = a (.wire 752 17) ∧ a (.wire 32 31) = a (.wire 752 18) ∧ a (.wire 32 31) = a (.wire 752 20) ∧ a (.virt 6379) = a (.wire 752 21) ∧ a (.wire 32 31) = a (.wire 752 22) ∧ a (.wire 32 31) = a (.wire 752 24) ∧ a (.virt 6380) = a (.wire 752 25) ∧ a (.wire 32 31) = a (.wire 752 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1451, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1451, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1452 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 32 31) = a (.wire 752 28) ∧ a (.virt 6381) = a (.wire 752 29) ∧ a (.wire 32 31) = a (.wire 752 30) ∧ a (.wire 32 31) = a (.wire 752 32) ∧ a (.virt 6382) = a (.wire 752 33) ∧ a (.wire 32 31) = a (.wire 752 34) ∧ a (.wire 32 31) = a (.wire 752 36) ∧ a (.virt 6383) = a (.wire 752 37) ∧ a (.wire 32 31) = a (.wire 752 38) ∧ a (.wire 32 31) = a (.wire 752 40) ∧ a (.virt 6384) = a (.wire 752 41) ∧ a (.wire 32 31) = a (.wire 752 42) ∧ a (.wire 32 31) = a (.wire 752 44) ∧ a (.virt 6385) = a (.wire 752 45) ∧ a (.wire 32 31) = a (.wire 752 46) ∧ a (.wire 32 31) = a (.wire 752 48) ∧ a (.virt 6386) = a (.wire 752 49) ∧ a (.wire 32 31) = a (.wire 752 50) ∧ a (.wire 32 31) = a (.wire 752 52) ∧ a (.virt 6387) = a (.wire 752 53) ∧ a (.wire 32 31) = a (.wire 752 54) ∧ a (.wire 32 31) = a (.wire 752 56) ∧ a (.virt 6388) = a (.wire 752 57) ∧ a (.wire 32 31) = a (.wire 752 58) ∧ a (.wire 32 31) = a (.wire 752 60) ∧ a (.virt 6389) = a (.wire 752 61) ∧ a (.wire 32 31) = a (.wire 752 62) ∧ a (.wire 32 31) = a (.wire 752 64) ∧ a (.virt 6390) = a (.wire 752 65) ∧ a (.wire 32 31) = a (.wire 752 66) ∧ a (.wire 32 31) = a (.wire 752 68) ∧ a (.virt 6391) = a (.wire 752 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1452, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1452, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1453 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 32 31) = a (.wire 752 70) ∧ a (.wire 32 31) = a (.wire 752 72) ∧ a (.virt 6392) = a (.wire 752 73) ∧ a (.wire 32 31) = a (.wire 752 74) ∧ a (.wire 32 31) = a (.wire 752 76) ∧ a (.virt 6393) = a (.wire 752 77) ∧ a (.wire 32 31) = a (.wire 752 78) ∧ a (.wire 32 31) = a (.wire 753 0) ∧ a (.virt 6394) = a (.wire 753 1) ∧ a (.wire 32 31) = a (.wire 753 2) ∧ a (.wire 32 31) = a (.wire 753 4) ∧ a (.virt 6395) = a (.wire 753 5) ∧ a (.wire 32 31) = a (.wire 753 6) ∧ a (.wire 32 31) = a (.wire 753 8) ∧ a (.virt 6396) = a (.wire 753 9) ∧ a (.wire 32 31) = a (.wire 753 10) ∧ a (.wire 32 31) = a (.wire 753 12) ∧ a (.virt 6397) = a (.wire 753 13) ∧ a (.wire 32 31) = a (.wire 753 14) ∧ a (.wire 32 31) = a (.wire 753 16) ∧ a (.virt 6398) = a (.wire 753 17) ∧ a (.wire 32 31) = a (.wire 753 18) ∧ a (.wire 32 31) = a (.wire 753 20) ∧ a (.virt 6399) = a (.wire 753 21) ∧ a (.wire 32 31) = a (.wire 753 22) ∧ a (.wire 32 31) = a (.wire 753 24) ∧ a (.virt 6400) = a (.wire 753 25) ∧ a (.wire 32 31) = a (.wire 753 26) ∧ a (.wire 32 31) = a (.wire 753 28) ∧ a (.virt 6401) = a (.wire 753 29) ∧ a (.wire 32 31) = a (.wire 753 30) ∧ a (.wire 32 67) = a (.wire 753 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1453, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1453, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1454 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 6570) = a (.wire 753 33) ∧ a (.wire 32 67) = a (.wire 753 34) ∧ a (.wire 32 67) = a (.wire 753 36) ∧ a (.virt 6571) = a (.wire 753 37) ∧ a (.wire 32 67) = a (.wire 753 38) ∧ a (.wire 32 67) = a (.wire 753 40) ∧ a (.virt 6572) = a (.wire 753 41) ∧ a (.wire 32 67) = a (.wire 753 42) ∧ a (.wire 32 67) = a (.wire 753 44) ∧ a (.virt 6573) = a (.wire 753 45) ∧ a (.wire 32 67) = a (.wire 753 46) ∧ a (.wire 32 67) = a (.wire 753 48) ∧ a (.virt 6574) = a (.wire 753 49) ∧ a (.wire 32 67) = a (.wire 753 50) ∧ a (.wire 32 67) = a (.wire 753 52) ∧ a (.virt 6575) = a (.wire 753 53) ∧ a (.wire 32 67) = a (.wire 753 54) ∧ a (.wire 32 67) = a (.wire 753 56) ∧ a (.virt 6576) = a (.wire 753 57) ∧ a (.wire 32 67) = a (.wire 753 58) ∧ a (.wire 32 67) = a (.wire 753 60) ∧ a (.virt 6577) = a (.wire 753 61) ∧ a (.wire 32 67) = a (.wire 753 62) ∧ a (.wire 32 67) = a (.wire 753 64) ∧ a (.virt 6578) = a (.wire 753 65) ∧ a (.wire 32 67) = a (.wire 753 66) ∧ a (.wire 32 67) = a (.wire 753 68) ∧ a (.virt 6579) = a (.wire 753 69) ∧ a (.wire 32 67) = a (.wire 753 70) ∧ a (.wire 32 67) = a (.wire 753 72) ∧ a (.virt 6580) = a (.wire 753 73) ∧ a (.wire 32 67) = a (.wire 753 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1454, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1454, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1455 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 32 67) = a (.wire 753 76) ∧ a (.virt 6581) = a (.wire 753 77) ∧ a (.wire 32 67) = a (.wire 753 78) ∧ a (.wire 32 67) = a (.wire 754 0) ∧ a (.virt 6582) = a (.wire 754 1) ∧ a (.wire 32 67) = a (.wire 754 2) ∧ a (.wire 32 67) = a (.wire 754 4) ∧ a (.virt 6583) = a (.wire 754 5) ∧ a (.wire 32 67) = a (.wire 754 6) ∧ a (.wire 32 67) = a (.wire 754 8) ∧ a (.virt 6584) = a (.wire 754 9) ∧ a (.wire 32 67) = a (.wire 754 10) ∧ a (.wire 32 67) = a (.wire 754 12) ∧ a (.virt 6585) = a (.wire 754 13) ∧ a (.wire 32 67) = a (.wire 754 14) ∧ a (.wire 32 67) = a (.wire 754 16) ∧ a (.virt 6586) = a (.wire 754 17) ∧ a (.wire 32 67) = a (.wire 754 18) ∧ a (.wire 32 67) = a (.wire 754 20) ∧ a (.virt 6587) = a (.wire 754 21) ∧ a (.wire 32 67) = a (.wire 754 22) ∧ a (.wire 32 67) = a (.wire 754 24) ∧ a (.virt 6588) = a (.wire 754 25) ∧ a (.wire 32 67) = a (.wire 754 26) ∧ a (.wire 32 67) = a (.wire 754 28) ∧ a (.virt 6589) = a (.wire 754 29) ∧ a (.wire 32 67) = a (.wire 754 30) ∧ a (.wire 32 67) = a (.wire 754 32) ∧ a (.virt 6590) = a (.wire 754 33) ∧ a (.wire 32 67) = a (.wire 754 34) ∧ a (.wire 32 67) = a (.wire 754 36) ∧ a (.virt 6591) = a (.wire 754 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1455, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1455, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1456 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 32 67) = a (.wire 754 38) ∧ a (.wire 32 67) = a (.wire 754 40) ∧ a (.virt 6592) = a (.wire 754 41) ∧ a (.wire 32 67) = a (.wire 754 42) ∧ a (.wire 32 67) = a (.wire 754 44) ∧ a (.virt 6593) = a (.wire 754 45) ∧ a (.wire 32 67) = a (.wire 754 46) ∧ a (.wire 32 67) = a (.wire 754 48) ∧ a (.virt 6594) = a (.wire 754 49) ∧ a (.wire 32 67) = a (.wire 754 50) ∧ a (.wire 32 67) = a (.wire 754 52) ∧ a (.virt 6595) = a (.wire 754 53) ∧ a (.wire 32 67) = a (.wire 754 54) ∧ a (.wire 32 67) = a (.wire 754 56) ∧ a (.virt 6596) = a (.wire 754 57) ∧ a (.wire 32 67) = a (.wire 754 58) ∧ a (.wire 32 67) = a (.wire 754 60) ∧ a (.virt 6597) = a (.wire 754 61) ∧ a (.wire 32 67) = a (.wire 754 62) ∧ a (.wire 32 67) = a (.wire 754 64) ∧ a (.virt 6598) = a (.wire 754 65) ∧ a (.wire 32 67) = a (.wire 754 66) ∧ a (.wire 32 67) = a (.wire 754 68) ∧ a (.virt 6599) = a (.wire 754 69) ∧ a (.wire 32 67) = a (.wire 754 70) ∧ a (.wire 32 67) = a (.wire 754 72) ∧ a (.virt 6600) = a (.wire 754 73) ∧ a (.wire 32 67) = a (.wire 754 74) ∧ a (.wire 32 67) = a (.wire 754 76) ∧ a (.virt 6601) = a (.wire 754 77) ∧ a (.wire 32 67) = a (.wire 754 78) ∧ a (.wire 35 23) = a (.wire 755 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1456, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1456, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1457 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 6770) = a (.wire 755 1) ∧ a (.wire 35 23) = a (.wire 755 2) ∧ a (.wire 35 23) = a (.wire 755 4) ∧ a (.virt 6771) = a (.wire 755 5) ∧ a (.wire 35 23) = a (.wire 755 6) ∧ a (.wire 35 23) = a (.wire 755 8) ∧ a (.virt 6772) = a (.wire 755 9) ∧ a (.wire 35 23) = a (.wire 755 10) ∧ a (.wire 35 23) = a (.wire 755 12) ∧ a (.virt 6773) = a (.wire 755 13) ∧ a (.wire 35 23) = a (.wire 755 14) ∧ a (.wire 35 23) = a (.wire 755 16) ∧ a (.virt 6774) = a (.wire 755 17) ∧ a (.wire 35 23) = a (.wire 755 18) ∧ a (.wire 35 23) = a (.wire 755 20) ∧ a (.virt 6775) = a (.wire 755 21) ∧ a (.wire 35 23) = a (.wire 755 22) ∧ a (.wire 35 23) = a (.wire 755 24) ∧ a (.virt 6776) = a (.wire 755 25) ∧ a (.wire 35 23) = a (.wire 755 26) ∧ a (.wire 35 23) = a (.wire 755 28) ∧ a (.virt 6777) = a (.wire 755 29) ∧ a (.wire 35 23) = a (.wire 755 30) ∧ a (.wire 35 23) = a (.wire 755 32) ∧ a (.virt 6778) = a (.wire 755 33) ∧ a (.wire 35 23) = a (.wire 755 34) ∧ a (.wire 35 23) = a (.wire 755 36) ∧ a (.virt 6779) = a (.wire 755 37) ∧ a (.wire 35 23) = a (.wire 755 38) ∧ a (.wire 35 23) = a (.wire 755 40) ∧ a (.virt 6780) = a (.wire 755 41) ∧ a (.wire 35 23) = a (.wire 755 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1457, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1457, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1458 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 35 23) = a (.wire 755 44) ∧ a (.virt 6781) = a (.wire 755 45) ∧ a (.wire 35 23) = a (.wire 755 46) ∧ a (.wire 35 23) = a (.wire 755 48) ∧ a (.virt 6782) = a (.wire 755 49) ∧ a (.wire 35 23) = a (.wire 755 50) ∧ a (.wire 35 23) = a (.wire 755 52) ∧ a (.virt 6783) = a (.wire 755 53) ∧ a (.wire 35 23) = a (.wire 755 54) ∧ a (.wire 35 23) = a (.wire 755 56) ∧ a (.virt 6784) = a (.wire 755 57) ∧ a (.wire 35 23) = a (.wire 755 58) ∧ a (.wire 35 23) = a (.wire 755 60) ∧ a (.virt 6785) = a (.wire 755 61) ∧ a (.wire 35 23) = a (.wire 755 62) ∧ a (.wire 35 23) = a (.wire 755 64) ∧ a (.virt 6786) = a (.wire 755 65) ∧ a (.wire 35 23) = a (.wire 755 66) ∧ a (.wire 35 23) = a (.wire 755 68) ∧ a (.virt 6787) = a (.wire 755 69) ∧ a (.wire 35 23) = a (.wire 755 70) ∧ a (.wire 35 23) = a (.wire 755 72) ∧ a (.virt 6788) = a (.wire 755 73) ∧ a (.wire 35 23) = a (.wire 755 74) ∧ a (.wire 35 23) = a (.wire 755 76) ∧ a (.virt 6789) = a (.wire 755 77) ∧ a (.wire 35 23) = a (.wire 755 78) ∧ a (.wire 35 23) = a (.wire 756 0) ∧ a (.virt 6790) = a (.wire 756 1) ∧ a (.wire 35 23) = a (.wire 756 2) ∧ a (.wire 35 23) = a (.wire 756 4) ∧ a (.virt 6791) = a (.wire 756 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1458, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1458, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1459 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 35 23) = a (.wire 756 6) ∧ a (.wire 35 23) = a (.wire 756 8) ∧ a (.virt 6792) = a (.wire 756 9) ∧ a (.wire 35 23) = a (.wire 756 10) ∧ a (.wire 35 23) = a (.wire 756 12) ∧ a (.virt 6793) = a (.wire 756 13) ∧ a (.wire 35 23) = a (.wire 756 14) ∧ a (.wire 35 23) = a (.wire 756 16) ∧ a (.virt 6794) = a (.wire 756 17) ∧ a (.wire 35 23) = a (.wire 756 18) ∧ a (.wire 35 23) = a (.wire 756 20) ∧ a (.virt 6795) = a (.wire 756 21) ∧ a (.wire 35 23) = a (.wire 756 22) ∧ a (.wire 35 23) = a (.wire 756 24) ∧ a (.virt 6796) = a (.wire 756 25) ∧ a (.wire 35 23) = a (.wire 756 26) ∧ a (.wire 35 23) = a (.wire 756 28) ∧ a (.virt 6797) = a (.wire 756 29) ∧ a (.wire 35 23) = a (.wire 756 30) ∧ a (.wire 35 23) = a (.wire 756 32) ∧ a (.virt 6798) = a (.wire 756 33) ∧ a (.wire 35 23) = a (.wire 756 34) ∧ a (.wire 35 23) = a (.wire 756 36) ∧ a (.virt 6799) = a (.wire 756 37) ∧ a (.wire 35 23) = a (.wire 756 38) ∧ a (.wire 35 23) = a (.wire 756 40) ∧ a (.virt 6800) = a (.wire 756 41) ∧ a (.wire 35 23) = a (.wire 756 42) ∧ a (.wire 35 23) = a (.wire 756 44) ∧ a (.virt 6801) = a (.wire 756 45) ∧ a (.wire 35 23) = a (.wire 756 46) ∧ a (.wire 35 59) = a (.wire 756 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1459, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1459, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1460 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 6970) = a (.wire 756 49) ∧ a (.wire 35 59) = a (.wire 756 50) ∧ a (.wire 35 59) = a (.wire 756 52) ∧ a (.virt 6971) = a (.wire 756 53) ∧ a (.wire 35 59) = a (.wire 756 54) ∧ a (.wire 35 59) = a (.wire 756 56) ∧ a (.virt 6972) = a (.wire 756 57) ∧ a (.wire 35 59) = a (.wire 756 58) ∧ a (.wire 35 59) = a (.wire 756 60) ∧ a (.virt 6973) = a (.wire 756 61) ∧ a (.wire 35 59) = a (.wire 756 62) ∧ a (.wire 35 59) = a (.wire 756 64) ∧ a (.virt 6974) = a (.wire 756 65) ∧ a (.wire 35 59) = a (.wire 756 66) ∧ a (.wire 35 59) = a (.wire 756 68) ∧ a (.virt 6975) = a (.wire 756 69) ∧ a (.wire 35 59) = a (.wire 756 70) ∧ a (.wire 35 59) = a (.wire 756 72) ∧ a (.virt 6976) = a (.wire 756 73) ∧ a (.wire 35 59) = a (.wire 756 74) ∧ a (.wire 35 59) = a (.wire 756 76) ∧ a (.virt 6977) = a (.wire 756 77) ∧ a (.wire 35 59) = a (.wire 756 78) ∧ a (.wire 35 59) = a (.wire 757 0) ∧ a (.virt 6978) = a (.wire 757 1) ∧ a (.wire 35 59) = a (.wire 757 2) ∧ a (.wire 35 59) = a (.wire 757 4) ∧ a (.virt 6979) = a (.wire 757 5) ∧ a (.wire 35 59) = a (.wire 757 6) ∧ a (.wire 35 59) = a (.wire 757 8) ∧ a (.virt 6980) = a (.wire 757 9) ∧ a (.wire 35 59) = a (.wire 757 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1460, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1460, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1461 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 35 59) = a (.wire 757 12) ∧ a (.virt 6981) = a (.wire 757 13) ∧ a (.wire 35 59) = a (.wire 757 14) ∧ a (.wire 35 59) = a (.wire 757 16) ∧ a (.virt 6982) = a (.wire 757 17) ∧ a (.wire 35 59) = a (.wire 757 18) ∧ a (.wire 35 59) = a (.wire 757 20) ∧ a (.virt 6983) = a (.wire 757 21) ∧ a (.wire 35 59) = a (.wire 757 22) ∧ a (.wire 35 59) = a (.wire 757 24) ∧ a (.virt 6984) = a (.wire 757 25) ∧ a (.wire 35 59) = a (.wire 757 26) ∧ a (.wire 35 59) = a (.wire 757 28) ∧ a (.virt 6985) = a (.wire 757 29) ∧ a (.wire 35 59) = a (.wire 757 30) ∧ a (.wire 35 59) = a (.wire 757 32) ∧ a (.virt 6986) = a (.wire 757 33) ∧ a (.wire 35 59) = a (.wire 757 34) ∧ a (.wire 35 59) = a (.wire 757 36) ∧ a (.virt 6987) = a (.wire 757 37) ∧ a (.wire 35 59) = a (.wire 757 38) ∧ a (.wire 35 59) = a (.wire 757 40) ∧ a (.virt 6988) = a (.wire 757 41) ∧ a (.wire 35 59) = a (.wire 757 42) ∧ a (.wire 35 59) = a (.wire 757 44) ∧ a (.virt 6989) = a (.wire 757 45) ∧ a (.wire 35 59) = a (.wire 757 46) ∧ a (.wire 35 59) = a (.wire 757 48) ∧ a (.virt 6990) = a (.wire 757 49) ∧ a (.wire 35 59) = a (.wire 757 50) ∧ a (.wire 35 59) = a (.wire 757 52) ∧ a (.virt 6991) = a (.wire 757 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1461, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1461, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1462 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 35 59) = a (.wire 757 54) ∧ a (.wire 35 59) = a (.wire 757 56) ∧ a (.virt 6992) = a (.wire 757 57) ∧ a (.wire 35 59) = a (.wire 757 58) ∧ a (.wire 35 59) = a (.wire 757 60) ∧ a (.virt 6993) = a (.wire 757 61) ∧ a (.wire 35 59) = a (.wire 757 62) ∧ a (.wire 35 59) = a (.wire 757 64) ∧ a (.virt 6994) = a (.wire 757 65) ∧ a (.wire 35 59) = a (.wire 757 66) ∧ a (.wire 35 59) = a (.wire 757 68) ∧ a (.virt 6995) = a (.wire 757 69) ∧ a (.wire 35 59) = a (.wire 757 70) ∧ a (.wire 35 59) = a (.wire 757 72) ∧ a (.virt 6996) = a (.wire 757 73) ∧ a (.wire 35 59) = a (.wire 757 74) ∧ a (.wire 35 59) = a (.wire 757 76) ∧ a (.virt 6997) = a (.wire 757 77) ∧ a (.wire 35 59) = a (.wire 757 78) ∧ a (.wire 35 59) = a (.wire 758 0) ∧ a (.virt 6998) = a (.wire 758 1) ∧ a (.wire 35 59) = a (.wire 758 2) ∧ a (.wire 35 59) = a (.wire 758 4) ∧ a (.virt 6999) = a (.wire 758 5) ∧ a (.wire 35 59) = a (.wire 758 6) ∧ a (.wire 35 59) = a (.wire 758 8) ∧ a (.virt 7000) = a (.wire 758 9) ∧ a (.wire 35 59) = a (.wire 758 10) ∧ a (.wire 35 59) = a (.wire 758 12) ∧ a (.virt 7001) = a (.wire 758 13) ∧ a (.wire 35 59) = a (.wire 758 14) ∧ a (.wire 37 15) = a (.wire 758 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1462, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1462, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1463 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 7170) = a (.wire 758 17) ∧ a (.wire 37 15) = a (.wire 758 18) ∧ a (.wire 37 15) = a (.wire 758 20) ∧ a (.virt 7171) = a (.wire 758 21) ∧ a (.wire 37 15) = a (.wire 758 22) ∧ a (.wire 37 15) = a (.wire 758 24) ∧ a (.virt 7172) = a (.wire 758 25) ∧ a (.wire 37 15) = a (.wire 758 26) ∧ a (.wire 37 15) = a (.wire 758 28) ∧ a (.virt 7173) = a (.wire 758 29) ∧ a (.wire 37 15) = a (.wire 758 30) ∧ a (.wire 37 15) = a (.wire 758 32) ∧ a (.virt 7174) = a (.wire 758 33) ∧ a (.wire 37 15) = a (.wire 758 34) ∧ a (.wire 37 15) = a (.wire 758 36) ∧ a (.virt 7175) = a (.wire 758 37) ∧ a (.wire 37 15) = a (.wire 758 38) ∧ a (.wire 37 15) = a (.wire 758 40) ∧ a (.virt 7176) = a (.wire 758 41) ∧ a (.wire 37 15) = a (.wire 758 42) ∧ a (.wire 37 15) = a (.wire 758 44) ∧ a (.virt 7177) = a (.wire 758 45) ∧ a (.wire 37 15) = a (.wire 758 46) ∧ a (.wire 37 15) = a (.wire 758 48) ∧ a (.virt 7178) = a (.wire 758 49) ∧ a (.wire 37 15) = a (.wire 758 50) ∧ a (.wire 37 15) = a (.wire 758 52) ∧ a (.virt 7179) = a (.wire 758 53) ∧ a (.wire 37 15) = a (.wire 758 54) ∧ a (.wire 37 15) = a (.wire 758 56) ∧ a (.virt 7180) = a (.wire 758 57) ∧ a (.wire 37 15) = a (.wire 758 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1463, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1463, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1464 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 37 15) = a (.wire 758 60) ∧ a (.virt 7181) = a (.wire 758 61) ∧ a (.wire 37 15) = a (.wire 758 62) ∧ a (.wire 37 15) = a (.wire 758 64) ∧ a (.virt 7182) = a (.wire 758 65) ∧ a (.wire 37 15) = a (.wire 758 66) ∧ a (.wire 37 15) = a (.wire 758 68) ∧ a (.virt 7183) = a (.wire 758 69) ∧ a (.wire 37 15) = a (.wire 758 70) ∧ a (.wire 37 15) = a (.wire 758 72) ∧ a (.virt 7184) = a (.wire 758 73) ∧ a (.wire 37 15) = a (.wire 758 74) ∧ a (.wire 37 15) = a (.wire 758 76) ∧ a (.virt 7185) = a (.wire 758 77) ∧ a (.wire 37 15) = a (.wire 758 78) ∧ a (.wire 37 15) = a (.wire 759 0) ∧ a (.virt 7186) = a (.wire 759 1) ∧ a (.wire 37 15) = a (.wire 759 2) ∧ a (.wire 37 15) = a (.wire 759 4) ∧ a (.virt 7187) = a (.wire 759 5) ∧ a (.wire 37 15) = a (.wire 759 6) ∧ a (.wire 37 15) = a (.wire 759 8) ∧ a (.virt 7188) = a (.wire 759 9) ∧ a (.wire 37 15) = a (.wire 759 10) ∧ a (.wire 37 15) = a (.wire 759 12) ∧ a (.virt 7189) = a (.wire 759 13) ∧ a (.wire 37 15) = a (.wire 759 14) ∧ a (.wire 37 15) = a (.wire 759 16) ∧ a (.virt 7190) = a (.wire 759 17) ∧ a (.wire 37 15) = a (.wire 759 18) ∧ a (.wire 37 15) = a (.wire 759 20) ∧ a (.virt 7191) = a (.wire 759 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1464, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1464, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1465 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 37 15) = a (.wire 759 22) ∧ a (.wire 37 15) = a (.wire 759 24) ∧ a (.virt 7192) = a (.wire 759 25) ∧ a (.wire 37 15) = a (.wire 759 26) ∧ a (.wire 37 15) = a (.wire 759 28) ∧ a (.virt 7193) = a (.wire 759 29) ∧ a (.wire 37 15) = a (.wire 759 30) ∧ a (.wire 37 15) = a (.wire 759 32) ∧ a (.virt 7194) = a (.wire 759 33) ∧ a (.wire 37 15) = a (.wire 759 34) ∧ a (.wire 37 15) = a (.wire 759 36) ∧ a (.virt 7195) = a (.wire 759 37) ∧ a (.wire 37 15) = a (.wire 759 38) ∧ a (.wire 37 15) = a (.wire 759 40) ∧ a (.virt 7196) = a (.wire 759 41) ∧ a (.wire 37 15) = a (.wire 759 42) ∧ a (.wire 37 15) = a (.wire 759 44) ∧ a (.virt 7197) = a (.wire 759 45) ∧ a (.wire 37 15) = a (.wire 759 46) ∧ a (.wire 37 15) = a (.wire 759 48) ∧ a (.virt 7198) = a (.wire 759 49) ∧ a (.wire 37 15) = a (.wire 759 50) ∧ a (.wire 37 15) = a (.wire 759 52) ∧ a (.virt 7199) = a (.wire 759 53) ∧ a (.wire 37 15) = a (.wire 759 54) ∧ a (.wire 37 15) = a (.wire 759 56) ∧ a (.virt 7200) = a (.wire 759 57) ∧ a (.wire 37 15) = a (.wire 759 58) ∧ a (.wire 37 15) = a (.wire 759 60) ∧ a (.virt 7201) = a (.wire 759 61) ∧ a (.wire 37 15) = a (.wire 759 62) ∧ a (.wire 37 51) = a (.wire 759 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1465, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1465, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1466 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 7370) = a (.wire 759 65) ∧ a (.wire 37 51) = a (.wire 759 66) ∧ a (.wire 37 51) = a (.wire 759 68) ∧ a (.virt 7371) = a (.wire 759 69) ∧ a (.wire 37 51) = a (.wire 759 70) ∧ a (.wire 37 51) = a (.wire 759 72) ∧ a (.virt 7372) = a (.wire 759 73) ∧ a (.wire 37 51) = a (.wire 759 74) ∧ a (.wire 37 51) = a (.wire 759 76) ∧ a (.virt 7373) = a (.wire 759 77) ∧ a (.wire 37 51) = a (.wire 759 78) ∧ a (.wire 37 51) = a (.wire 760 0) ∧ a (.virt 7374) = a (.wire 760 1) ∧ a (.wire 37 51) = a (.wire 760 2) ∧ a (.wire 37 51) = a (.wire 760 4) ∧ a (.virt 7375) = a (.wire 760 5) ∧ a (.wire 37 51) = a (.wire 760 6) ∧ a (.wire 37 51) = a (.wire 760 8) ∧ a (.virt 7376) = a (.wire 760 9) ∧ a (.wire 37 51) = a (.wire 760 10) ∧ a (.wire 37 51) = a (.wire 760 12) ∧ a (.virt 7377) = a (.wire 760 13) ∧ a (.wire 37 51) = a (.wire 760 14) ∧ a (.wire 37 51) = a (.wire 760 16) ∧ a (.virt 7378) = a (.wire 760 17) ∧ a (.wire 37 51) = a (.wire 760 18) ∧ a (.wire 37 51) = a (.wire 760 20) ∧ a (.virt 7379) = a (.wire 760 21) ∧ a (.wire 37 51) = a (.wire 760 22) ∧ a (.wire 37 51) = a (.wire 760 24) ∧ a (.virt 7380) = a (.wire 760 25) ∧ a (.wire 37 51) = a (.wire 760 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1466, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1466, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1467 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 37 51) = a (.wire 760 28) ∧ a (.virt 7381) = a (.wire 760 29) ∧ a (.wire 37 51) = a (.wire 760 30) ∧ a (.wire 37 51) = a (.wire 760 32) ∧ a (.virt 7382) = a (.wire 760 33) ∧ a (.wire 37 51) = a (.wire 760 34) ∧ a (.wire 37 51) = a (.wire 760 36) ∧ a (.virt 7383) = a (.wire 760 37) ∧ a (.wire 37 51) = a (.wire 760 38) ∧ a (.wire 37 51) = a (.wire 760 40) ∧ a (.virt 7384) = a (.wire 760 41) ∧ a (.wire 37 51) = a (.wire 760 42) ∧ a (.wire 37 51) = a (.wire 760 44) ∧ a (.virt 7385) = a (.wire 760 45) ∧ a (.wire 37 51) = a (.wire 760 46) ∧ a (.wire 37 51) = a (.wire 760 48) ∧ a (.virt 7386) = a (.wire 760 49) ∧ a (.wire 37 51) = a (.wire 760 50) ∧ a (.wire 37 51) = a (.wire 760 52) ∧ a (.virt 7387) = a (.wire 760 53) ∧ a (.wire 37 51) = a (.wire 760 54) ∧ a (.wire 37 51) = a (.wire 760 56) ∧ a (.virt 7388) = a (.wire 760 57) ∧ a (.wire 37 51) = a (.wire 760 58) ∧ a (.wire 37 51) = a (.wire 760 60) ∧ a (.virt 7389) = a (.wire 760 61) ∧ a (.wire 37 51) = a (.wire 760 62) ∧ a (.wire 37 51) = a (.wire 760 64) ∧ a (.virt 7390) = a (.wire 760 65) ∧ a (.wire 37 51) = a (.wire 760 66) ∧ a (.wire 37 51) = a (.wire 760 68) ∧ a (.virt 7391) = a (.wire 760 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1467, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1467, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1468 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 37 51) = a (.wire 760 70) ∧ a (.wire 37 51) = a (.wire 760 72) ∧ a (.virt 7392) = a (.wire 760 73) ∧ a (.wire 37 51) = a (.wire 760 74) ∧ a (.wire 37 51) = a (.wire 760 76) ∧ a (.virt 7393) = a (.wire 760 77) ∧ a (.wire 37 51) = a (.wire 760 78) ∧ a (.wire 37 51) = a (.wire 761 0) ∧ a (.virt 7394) = a (.wire 761 1) ∧ a (.wire 37 51) = a (.wire 761 2) ∧ a (.wire 37 51) = a (.wire 761 4) ∧ a (.virt 7395) = a (.wire 761 5) ∧ a (.wire 37 51) = a (.wire 761 6) ∧ a (.wire 37 51) = a (.wire 761 8) ∧ a (.virt 7396) = a (.wire 761 9) ∧ a (.wire 37 51) = a (.wire 761 10) ∧ a (.wire 37 51) = a (.wire 761 12) ∧ a (.virt 7397) = a (.wire 761 13) ∧ a (.wire 37 51) = a (.wire 761 14) ∧ a (.wire 37 51) = a (.wire 761 16) ∧ a (.virt 7398) = a (.wire 761 17) ∧ a (.wire 37 51) = a (.wire 761 18) ∧ a (.wire 37 51) = a (.wire 761 20) ∧ a (.virt 7399) = a (.wire 761 21) ∧ a (.wire 37 51) = a (.wire 761 22) ∧ a (.wire 37 51) = a (.wire 761 24) ∧ a (.virt 7400) = a (.wire 761 25) ∧ a (.wire 37 51) = a (.wire 761 26) ∧ a (.wire 37 51) = a (.wire 761 28) ∧ a (.virt 7401) = a (.wire 761 29) ∧ a (.wire 37 51) = a (.wire 761 30) ∧ a (.wire 39 7) = a (.wire 761 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1468, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1468, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1469 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 7570) = a (.wire 761 33) ∧ a (.wire 39 7) = a (.wire 761 34) ∧ a (.wire 39 7) = a (.wire 761 36) ∧ a (.virt 7571) = a (.wire 761 37) ∧ a (.wire 39 7) = a (.wire 761 38) ∧ a (.wire 39 7) = a (.wire 761 40) ∧ a (.virt 7572) = a (.wire 761 41) ∧ a (.wire 39 7) = a (.wire 761 42) ∧ a (.wire 39 7) = a (.wire 761 44) ∧ a (.virt 7573) = a (.wire 761 45) ∧ a (.wire 39 7) = a (.wire 761 46) ∧ a (.wire 39 7) = a (.wire 761 48) ∧ a (.virt 7574) = a (.wire 761 49) ∧ a (.wire 39 7) = a (.wire 761 50) ∧ a (.wire 39 7) = a (.wire 761 52) ∧ a (.virt 7575) = a (.wire 761 53) ∧ a (.wire 39 7) = a (.wire 761 54) ∧ a (.wire 39 7) = a (.wire 761 56) ∧ a (.virt 7576) = a (.wire 761 57) ∧ a (.wire 39 7) = a (.wire 761 58) ∧ a (.wire 39 7) = a (.wire 761 60) ∧ a (.virt 7577) = a (.wire 761 61) ∧ a (.wire 39 7) = a (.wire 761 62) ∧ a (.wire 39 7) = a (.wire 761 64) ∧ a (.virt 7578) = a (.wire 761 65) ∧ a (.wire 39 7) = a (.wire 761 66) ∧ a (.wire 39 7) = a (.wire 761 68) ∧ a (.virt 7579) = a (.wire 761 69) ∧ a (.wire 39 7) = a (.wire 761 70) ∧ a (.wire 39 7) = a (.wire 761 72) ∧ a (.virt 7580) = a (.wire 761 73) ∧ a (.wire 39 7) = a (.wire 761 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1469, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1469, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1470 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 39 7) = a (.wire 761 76) ∧ a (.virt 7581) = a (.wire 761 77) ∧ a (.wire 39 7) = a (.wire 761 78) ∧ a (.wire 39 7) = a (.wire 762 0) ∧ a (.virt 7582) = a (.wire 762 1) ∧ a (.wire 39 7) = a (.wire 762 2) ∧ a (.wire 39 7) = a (.wire 762 4) ∧ a (.virt 7583) = a (.wire 762 5) ∧ a (.wire 39 7) = a (.wire 762 6) ∧ a (.wire 39 7) = a (.wire 762 8) ∧ a (.virt 7584) = a (.wire 762 9) ∧ a (.wire 39 7) = a (.wire 762 10) ∧ a (.wire 39 7) = a (.wire 762 12) ∧ a (.virt 7585) = a (.wire 762 13) ∧ a (.wire 39 7) = a (.wire 762 14) ∧ a (.wire 39 7) = a (.wire 762 16) ∧ a (.virt 7586) = a (.wire 762 17) ∧ a (.wire 39 7) = a (.wire 762 18) ∧ a (.wire 39 7) = a (.wire 762 20) ∧ a (.virt 7587) = a (.wire 762 21) ∧ a (.wire 39 7) = a (.wire 762 22) ∧ a (.wire 39 7) = a (.wire 762 24) ∧ a (.virt 7588) = a (.wire 762 25) ∧ a (.wire 39 7) = a (.wire 762 26) ∧ a (.wire 39 7) = a (.wire 762 28) ∧ a (.virt 7589) = a (.wire 762 29) ∧ a (.wire 39 7) = a (.wire 762 30) ∧ a (.wire 39 7) = a (.wire 762 32) ∧ a (.virt 7590) = a (.wire 762 33) ∧ a (.wire 39 7) = a (.wire 762 34) ∧ a (.wire 39 7) = a (.wire 762 36) ∧ a (.virt 7591) = a (.wire 762 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1470, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1470, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1471 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 39 7) = a (.wire 762 38) ∧ a (.wire 39 7) = a (.wire 762 40) ∧ a (.virt 7592) = a (.wire 762 41) ∧ a (.wire 39 7) = a (.wire 762 42) ∧ a (.wire 39 7) = a (.wire 762 44) ∧ a (.virt 7593) = a (.wire 762 45) ∧ a (.wire 39 7) = a (.wire 762 46) ∧ a (.wire 39 7) = a (.wire 762 48) ∧ a (.virt 7594) = a (.wire 762 49) ∧ a (.wire 39 7) = a (.wire 762 50) ∧ a (.wire 39 7) = a (.wire 762 52) ∧ a (.virt 7595) = a (.wire 762 53) ∧ a (.wire 39 7) = a (.wire 762 54) ∧ a (.wire 39 7) = a (.wire 762 56) ∧ a (.virt 7596) = a (.wire 762 57) ∧ a (.wire 39 7) = a (.wire 762 58) ∧ a (.wire 39 7) = a (.wire 762 60) ∧ a (.virt 7597) = a (.wire 762 61) ∧ a (.wire 39 7) = a (.wire 762 62) ∧ a (.wire 39 7) = a (.wire 762 64) ∧ a (.virt 7598) = a (.wire 762 65) ∧ a (.wire 39 7) = a (.wire 762 66) ∧ a (.wire 39 7) = a (.wire 762 68) ∧ a (.virt 7599) = a (.wire 762 69) ∧ a (.wire 39 7) = a (.wire 762 70) ∧ a (.wire 39 7) = a (.wire 762 72) ∧ a (.virt 7600) = a (.wire 762 73) ∧ a (.wire 39 7) = a (.wire 762 74) ∧ a (.wire 39 7) = a (.wire 762 76) ∧ a (.virt 7601) = a (.wire 762 77) ∧ a (.wire 39 7) = a (.wire 762 78) ∧ a (.wire 39 43) = a (.wire 763 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1471, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1471, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1472 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 7770) = a (.wire 763 1) ∧ a (.wire 39 43) = a (.wire 763 2) ∧ a (.wire 39 43) = a (.wire 763 4) ∧ a (.virt 7771) = a (.wire 763 5) ∧ a (.wire 39 43) = a (.wire 763 6) ∧ a (.wire 39 43) = a (.wire 763 8) ∧ a (.virt 7772) = a (.wire 763 9) ∧ a (.wire 39 43) = a (.wire 763 10) ∧ a (.wire 39 43) = a (.wire 763 12) ∧ a (.virt 7773) = a (.wire 763 13) ∧ a (.wire 39 43) = a (.wire 763 14) ∧ a (.wire 39 43) = a (.wire 763 16) ∧ a (.virt 7774) = a (.wire 763 17) ∧ a (.wire 39 43) = a (.wire 763 18) ∧ a (.wire 39 43) = a (.wire 763 20) ∧ a (.virt 7775) = a (.wire 763 21) ∧ a (.wire 39 43) = a (.wire 763 22) ∧ a (.wire 39 43) = a (.wire 763 24) ∧ a (.virt 7776) = a (.wire 763 25) ∧ a (.wire 39 43) = a (.wire 763 26) ∧ a (.wire 39 43) = a (.wire 763 28) ∧ a (.virt 7777) = a (.wire 763 29) ∧ a (.wire 39 43) = a (.wire 763 30) ∧ a (.wire 39 43) = a (.wire 763 32) ∧ a (.virt 7778) = a (.wire 763 33) ∧ a (.wire 39 43) = a (.wire 763 34) ∧ a (.wire 39 43) = a (.wire 763 36) ∧ a (.virt 7779) = a (.wire 763 37) ∧ a (.wire 39 43) = a (.wire 763 38) ∧ a (.wire 39 43) = a (.wire 763 40) ∧ a (.virt 7780) = a (.wire 763 41) ∧ a (.wire 39 43) = a (.wire 763 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1472, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1472, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1473 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 39 43) = a (.wire 763 44) ∧ a (.virt 7781) = a (.wire 763 45) ∧ a (.wire 39 43) = a (.wire 763 46) ∧ a (.wire 39 43) = a (.wire 763 48) ∧ a (.virt 7782) = a (.wire 763 49) ∧ a (.wire 39 43) = a (.wire 763 50) ∧ a (.wire 39 43) = a (.wire 763 52) ∧ a (.virt 7783) = a (.wire 763 53) ∧ a (.wire 39 43) = a (.wire 763 54) ∧ a (.wire 39 43) = a (.wire 763 56) ∧ a (.virt 7784) = a (.wire 763 57) ∧ a (.wire 39 43) = a (.wire 763 58) ∧ a (.wire 39 43) = a (.wire 763 60) ∧ a (.virt 7785) = a (.wire 763 61) ∧ a (.wire 39 43) = a (.wire 763 62) ∧ a (.wire 39 43) = a (.wire 763 64) ∧ a (.virt 7786) = a (.wire 763 65) ∧ a (.wire 39 43) = a (.wire 763 66) ∧ a (.wire 39 43) = a (.wire 763 68) ∧ a (.virt 7787) = a (.wire 763 69) ∧ a (.wire 39 43) = a (.wire 763 70) ∧ a (.wire 39 43) = a (.wire 763 72) ∧ a (.virt 7788) = a (.wire 763 73) ∧ a (.wire 39 43) = a (.wire 763 74) ∧ a (.wire 39 43) = a (.wire 763 76) ∧ a (.virt 7789) = a (.wire 763 77) ∧ a (.wire 39 43) = a (.wire 763 78) ∧ a (.wire 39 43) = a (.wire 764 0) ∧ a (.virt 7790) = a (.wire 764 1) ∧ a (.wire 39 43) = a (.wire 764 2) ∧ a (.wire 39 43) = a (.wire 764 4) ∧ a (.virt 7791) = a (.wire 764 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1473, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1473, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1474 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 39 43) = a (.wire 764 6) ∧ a (.wire 39 43) = a (.wire 764 8) ∧ a (.virt 7792) = a (.wire 764 9) ∧ a (.wire 39 43) = a (.wire 764 10) ∧ a (.wire 39 43) = a (.wire 764 12) ∧ a (.virt 7793) = a (.wire 764 13) ∧ a (.wire 39 43) = a (.wire 764 14) ∧ a (.wire 39 43) = a (.wire 764 16) ∧ a (.virt 7794) = a (.wire 764 17) ∧ a (.wire 39 43) = a (.wire 764 18) ∧ a (.wire 39 43) = a (.wire 764 20) ∧ a (.virt 7795) = a (.wire 764 21) ∧ a (.wire 39 43) = a (.wire 764 22) ∧ a (.wire 39 43) = a (.wire 764 24) ∧ a (.virt 7796) = a (.wire 764 25) ∧ a (.wire 39 43) = a (.wire 764 26) ∧ a (.wire 39 43) = a (.wire 764 28) ∧ a (.virt 7797) = a (.wire 764 29) ∧ a (.wire 39 43) = a (.wire 764 30) ∧ a (.wire 39 43) = a (.wire 764 32) ∧ a (.virt 7798) = a (.wire 764 33) ∧ a (.wire 39 43) = a (.wire 764 34) ∧ a (.wire 39 43) = a (.wire 764 36) ∧ a (.virt 7799) = a (.wire 764 37) ∧ a (.wire 39 43) = a (.wire 764 38) ∧ a (.wire 39 43) = a (.wire 764 40) ∧ a (.virt 7800) = a (.wire 764 41) ∧ a (.wire 39 43) = a (.wire 764 42) ∧ a (.wire 39 43) = a (.wire 764 44) ∧ a (.virt 7801) = a (.wire 764 45) ∧ a (.wire 39 43) = a (.wire 764 46) ∧ a (.wire 39 79) = a (.wire 764 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1474, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1474, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1475 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 7970) = a (.wire 764 49) ∧ a (.wire 39 79) = a (.wire 764 50) ∧ a (.wire 39 79) = a (.wire 764 52) ∧ a (.virt 7971) = a (.wire 764 53) ∧ a (.wire 39 79) = a (.wire 764 54) ∧ a (.wire 39 79) = a (.wire 764 56) ∧ a (.virt 7972) = a (.wire 764 57) ∧ a (.wire 39 79) = a (.wire 764 58) ∧ a (.wire 39 79) = a (.wire 764 60) ∧ a (.virt 7973) = a (.wire 764 61) ∧ a (.wire 39 79) = a (.wire 764 62) ∧ a (.wire 39 79) = a (.wire 764 64) ∧ a (.virt 7974) = a (.wire 764 65) ∧ a (.wire 39 79) = a (.wire 764 66) ∧ a (.wire 39 79) = a (.wire 764 68) ∧ a (.virt 7975) = a (.wire 764 69) ∧ a (.wire 39 79) = a (.wire 764 70) ∧ a (.wire 39 79) = a (.wire 764 72) ∧ a (.virt 7976) = a (.wire 764 73) ∧ a (.wire 39 79) = a (.wire 764 74) ∧ a (.wire 39 79) = a (.wire 764 76) ∧ a (.virt 7977) = a (.wire 764 77) ∧ a (.wire 39 79) = a (.wire 764 78) ∧ a (.wire 39 79) = a (.wire 765 0) ∧ a (.virt 7978) = a (.wire 765 1) ∧ a (.wire 39 79) = a (.wire 765 2) ∧ a (.wire 39 79) = a (.wire 765 4) ∧ a (.virt 7979) = a (.wire 765 5) ∧ a (.wire 39 79) = a (.wire 765 6) ∧ a (.wire 39 79) = a (.wire 765 8) ∧ a (.virt 7980) = a (.wire 765 9) ∧ a (.wire 39 79) = a (.wire 765 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1475, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1475, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1476 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 39 79) = a (.wire 765 12) ∧ a (.virt 7981) = a (.wire 765 13) ∧ a (.wire 39 79) = a (.wire 765 14) ∧ a (.wire 39 79) = a (.wire 765 16) ∧ a (.virt 7982) = a (.wire 765 17) ∧ a (.wire 39 79) = a (.wire 765 18) ∧ a (.wire 39 79) = a (.wire 765 20) ∧ a (.virt 7983) = a (.wire 765 21) ∧ a (.wire 39 79) = a (.wire 765 22) ∧ a (.wire 39 79) = a (.wire 765 24) ∧ a (.virt 7984) = a (.wire 765 25) ∧ a (.wire 39 79) = a (.wire 765 26) ∧ a (.wire 39 79) = a (.wire 765 28) ∧ a (.virt 7985) = a (.wire 765 29) ∧ a (.wire 39 79) = a (.wire 765 30) ∧ a (.wire 39 79) = a (.wire 765 32) ∧ a (.virt 7986) = a (.wire 765 33) ∧ a (.wire 39 79) = a (.wire 765 34) ∧ a (.wire 39 79) = a (.wire 765 36) ∧ a (.virt 7987) = a (.wire 765 37) ∧ a (.wire 39 79) = a (.wire 765 38) ∧ a (.wire 39 79) = a (.wire 765 40) ∧ a (.virt 7988) = a (.wire 765 41) ∧ a (.wire 39 79) = a (.wire 765 42) ∧ a (.wire 39 79) = a (.wire 765 44) ∧ a (.virt 7989) = a (.wire 765 45) ∧ a (.wire 39 79) = a (.wire 765 46) ∧ a (.wire 39 79) = a (.wire 765 48) ∧ a (.virt 7990) = a (.wire 765 49) ∧ a (.wire 39 79) = a (.wire 765 50) ∧ a (.wire 39 79) = a (.wire 765 52) ∧ a (.virt 7991) = a (.wire 765 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1476, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1476, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1477 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 39 79) = a (.wire 765 54) ∧ a (.wire 39 79) = a (.wire 765 56) ∧ a (.virt 7992) = a (.wire 765 57) ∧ a (.wire 39 79) = a (.wire 765 58) ∧ a (.wire 39 79) = a (.wire 765 60) ∧ a (.virt 7993) = a (.wire 765 61) ∧ a (.wire 39 79) = a (.wire 765 62) ∧ a (.wire 39 79) = a (.wire 765 64) ∧ a (.virt 7994) = a (.wire 765 65) ∧ a (.wire 39 79) = a (.wire 765 66) ∧ a (.wire 39 79) = a (.wire 765 68) ∧ a (.virt 7995) = a (.wire 765 69) ∧ a (.wire 39 79) = a (.wire 765 70) ∧ a (.wire 39 79) = a (.wire 765 72) ∧ a (.virt 7996) = a (.wire 765 73) ∧ a (.wire 39 79) = a (.wire 765 74) ∧ a (.wire 39 79) = a (.wire 765 76) ∧ a (.virt 7997) = a (.wire 765 77) ∧ a (.wire 39 79) = a (.wire 765 78) ∧ a (.wire 39 79) = a (.wire 766 0) ∧ a (.virt 7998) = a (.wire 766 1) ∧ a (.wire 39 79) = a (.wire 766 2) ∧ a (.wire 39 79) = a (.wire 766 4) ∧ a (.virt 7999) = a (.wire 766 5) ∧ a (.wire 39 79) = a (.wire 766 6) ∧ a (.wire 39 79) = a (.wire 766 8) ∧ a (.virt 8000) = a (.wire 766 9) ∧ a (.wire 39 79) = a (.wire 766 10) ∧ a (.wire 39 79) = a (.wire 766 12) ∧ a (.virt 8001) = a (.wire 766 13) ∧ a (.wire 39 79) = a (.wire 766 14) ∧ a (.wire 41 35) = a (.wire 766 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1477, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1477, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1478 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 8170) = a (.wire 766 17) ∧ a (.wire 41 35) = a (.wire 766 18) ∧ a (.wire 41 35) = a (.wire 766 20) ∧ a (.virt 8171) = a (.wire 766 21) ∧ a (.wire 41 35) = a (.wire 766 22) ∧ a (.wire 41 35) = a (.wire 766 24) ∧ a (.virt 8172) = a (.wire 766 25) ∧ a (.wire 41 35) = a (.wire 766 26) ∧ a (.wire 41 35) = a (.wire 766 28) ∧ a (.virt 8173) = a (.wire 766 29) ∧ a (.wire 41 35) = a (.wire 766 30) ∧ a (.wire 41 35) = a (.wire 766 32) ∧ a (.virt 8174) = a (.wire 766 33) ∧ a (.wire 41 35) = a (.wire 766 34) ∧ a (.wire 41 35) = a (.wire 766 36) ∧ a (.virt 8175) = a (.wire 766 37) ∧ a (.wire 41 35) = a (.wire 766 38) ∧ a (.wire 41 35) = a (.wire 766 40) ∧ a (.virt 8176) = a (.wire 766 41) ∧ a (.wire 41 35) = a (.wire 766 42) ∧ a (.wire 41 35) = a (.wire 766 44) ∧ a (.virt 8177) = a (.wire 766 45) ∧ a (.wire 41 35) = a (.wire 766 46) ∧ a (.wire 41 35) = a (.wire 766 48) ∧ a (.virt 8178) = a (.wire 766 49) ∧ a (.wire 41 35) = a (.wire 766 50) ∧ a (.wire 41 35) = a (.wire 766 52) ∧ a (.virt 8179) = a (.wire 766 53) ∧ a (.wire 41 35) = a (.wire 766 54) ∧ a (.wire 41 35) = a (.wire 766 56) ∧ a (.virt 8180) = a (.wire 766 57) ∧ a (.wire 41 35) = a (.wire 766 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1478, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1478, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1479 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 41 35) = a (.wire 766 60) ∧ a (.virt 8181) = a (.wire 766 61) ∧ a (.wire 41 35) = a (.wire 766 62) ∧ a (.wire 41 35) = a (.wire 766 64) ∧ a (.virt 8182) = a (.wire 766 65) ∧ a (.wire 41 35) = a (.wire 766 66) ∧ a (.wire 41 35) = a (.wire 766 68) ∧ a (.virt 8183) = a (.wire 766 69) ∧ a (.wire 41 35) = a (.wire 766 70) ∧ a (.wire 41 35) = a (.wire 766 72) ∧ a (.virt 8184) = a (.wire 766 73) ∧ a (.wire 41 35) = a (.wire 766 74) ∧ a (.wire 41 35) = a (.wire 766 76) ∧ a (.virt 8185) = a (.wire 766 77) ∧ a (.wire 41 35) = a (.wire 766 78) ∧ a (.wire 41 35) = a (.wire 767 0) ∧ a (.virt 8186) = a (.wire 767 1) ∧ a (.wire 41 35) = a (.wire 767 2) ∧ a (.wire 41 35) = a (.wire 767 4) ∧ a (.virt 8187) = a (.wire 767 5) ∧ a (.wire 41 35) = a (.wire 767 6) ∧ a (.wire 41 35) = a (.wire 767 8) ∧ a (.virt 8188) = a (.wire 767 9) ∧ a (.wire 41 35) = a (.wire 767 10) ∧ a (.wire 41 35) = a (.wire 767 12) ∧ a (.virt 8189) = a (.wire 767 13) ∧ a (.wire 41 35) = a (.wire 767 14) ∧ a (.wire 41 35) = a (.wire 767 16) ∧ a (.virt 8190) = a (.wire 767 17) ∧ a (.wire 41 35) = a (.wire 767 18) ∧ a (.wire 41 35) = a (.wire 767 20) ∧ a (.virt 8191) = a (.wire 767 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1479, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1479, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1480 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 41 35) = a (.wire 767 22) ∧ a (.wire 41 35) = a (.wire 767 24) ∧ a (.virt 8192) = a (.wire 767 25) ∧ a (.wire 41 35) = a (.wire 767 26) ∧ a (.wire 41 35) = a (.wire 767 28) ∧ a (.virt 8193) = a (.wire 767 29) ∧ a (.wire 41 35) = a (.wire 767 30) ∧ a (.wire 41 35) = a (.wire 767 32) ∧ a (.virt 8194) = a (.wire 767 33) ∧ a (.wire 41 35) = a (.wire 767 34) ∧ a (.wire 41 35) = a (.wire 767 36) ∧ a (.virt 8195) = a (.wire 767 37) ∧ a (.wire 41 35) = a (.wire 767 38) ∧ a (.wire 41 35) = a (.wire 767 40) ∧ a (.virt 8196) = a (.wire 767 41) ∧ a (.wire 41 35) = a (.wire 767 42) ∧ a (.wire 41 35) = a (.wire 767 44) ∧ a (.virt 8197) = a (.wire 767 45) ∧ a (.wire 41 35) = a (.wire 767 46) ∧ a (.wire 41 35) = a (.wire 767 48) ∧ a (.virt 8198) = a (.wire 767 49) ∧ a (.wire 41 35) = a (.wire 767 50) ∧ a (.wire 41 35) = a (.wire 767 52) ∧ a (.virt 8199) = a (.wire 767 53) ∧ a (.wire 41 35) = a (.wire 767 54) ∧ a (.wire 41 35) = a (.wire 767 56) ∧ a (.virt 8200) = a (.wire 767 57) ∧ a (.wire 41 35) = a (.wire 767 58) ∧ a (.wire 41 35) = a (.wire 767 60) ∧ a (.virt 8201) = a (.wire 767 61) ∧ a (.wire 41 35) = a (.wire 767 62) ∧ a (.wire 41 71) = a (.wire 767 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1480, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1480, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1481 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 8370) = a (.wire 767 65) ∧ a (.wire 41 71) = a (.wire 767 66) ∧ a (.wire 41 71) = a (.wire 767 68) ∧ a (.virt 8371) = a (.wire 767 69) ∧ a (.wire 41 71) = a (.wire 767 70) ∧ a (.wire 41 71) = a (.wire 767 72) ∧ a (.virt 8372) = a (.wire 767 73) ∧ a (.wire 41 71) = a (.wire 767 74) ∧ a (.wire 41 71) = a (.wire 767 76) ∧ a (.virt 8373) = a (.wire 767 77) ∧ a (.wire 41 71) = a (.wire 767 78) ∧ a (.wire 41 71) = a (.wire 768 0) ∧ a (.virt 8374) = a (.wire 768 1) ∧ a (.wire 41 71) = a (.wire 768 2) ∧ a (.wire 41 71) = a (.wire 768 4) ∧ a (.virt 8375) = a (.wire 768 5) ∧ a (.wire 41 71) = a (.wire 768 6) ∧ a (.wire 41 71) = a (.wire 768 8) ∧ a (.virt 8376) = a (.wire 768 9) ∧ a (.wire 41 71) = a (.wire 768 10) ∧ a (.wire 41 71) = a (.wire 768 12) ∧ a (.virt 8377) = a (.wire 768 13) ∧ a (.wire 41 71) = a (.wire 768 14) ∧ a (.wire 41 71) = a (.wire 768 16) ∧ a (.virt 8378) = a (.wire 768 17) ∧ a (.wire 41 71) = a (.wire 768 18) ∧ a (.wire 41 71) = a (.wire 768 20) ∧ a (.virt 8379) = a (.wire 768 21) ∧ a (.wire 41 71) = a (.wire 768 22) ∧ a (.wire 41 71) = a (.wire 768 24) ∧ a (.virt 8380) = a (.wire 768 25) ∧ a (.wire 41 71) = a (.wire 768 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1481, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1481, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1482 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 41 71) = a (.wire 768 28) ∧ a (.virt 8381) = a (.wire 768 29) ∧ a (.wire 41 71) = a (.wire 768 30) ∧ a (.wire 41 71) = a (.wire 768 32) ∧ a (.virt 8382) = a (.wire 768 33) ∧ a (.wire 41 71) = a (.wire 768 34) ∧ a (.wire 41 71) = a (.wire 768 36) ∧ a (.virt 8383) = a (.wire 768 37) ∧ a (.wire 41 71) = a (.wire 768 38) ∧ a (.wire 41 71) = a (.wire 768 40) ∧ a (.virt 8384) = a (.wire 768 41) ∧ a (.wire 41 71) = a (.wire 768 42) ∧ a (.wire 41 71) = a (.wire 768 44) ∧ a (.virt 8385) = a (.wire 768 45) ∧ a (.wire 41 71) = a (.wire 768 46) ∧ a (.wire 41 71) = a (.wire 768 48) ∧ a (.virt 8386) = a (.wire 768 49) ∧ a (.wire 41 71) = a (.wire 768 50) ∧ a (.wire 41 71) = a (.wire 768 52) ∧ a (.virt 8387) = a (.wire 768 53) ∧ a (.wire 41 71) = a (.wire 768 54) ∧ a (.wire 41 71) = a (.wire 768 56) ∧ a (.virt 8388) = a (.wire 768 57) ∧ a (.wire 41 71) = a (.wire 768 58) ∧ a (.wire 41 71) = a (.wire 768 60) ∧ a (.virt 8389) = a (.wire 768 61) ∧ a (.wire 41 71) = a (.wire 768 62) ∧ a (.wire 41 71) = a (.wire 768 64) ∧ a (.virt 8390) = a (.wire 768 65) ∧ a (.wire 41 71) = a (.wire 768 66) ∧ a (.wire 41 71) = a (.wire 768 68) ∧ a (.virt 8391) = a (.wire 768 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1482, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1482, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1483 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 41 71) = a (.wire 768 70) ∧ a (.wire 41 71) = a (.wire 768 72) ∧ a (.virt 8392) = a (.wire 768 73) ∧ a (.wire 41 71) = a (.wire 768 74) ∧ a (.wire 41 71) = a (.wire 768 76) ∧ a (.virt 8393) = a (.wire 768 77) ∧ a (.wire 41 71) = a (.wire 768 78) ∧ a (.wire 41 71) = a (.wire 769 0) ∧ a (.virt 8394) = a (.wire 769 1) ∧ a (.wire 41 71) = a (.wire 769 2) ∧ a (.wire 41 71) = a (.wire 769 4) ∧ a (.virt 8395) = a (.wire 769 5) ∧ a (.wire 41 71) = a (.wire 769 6) ∧ a (.wire 41 71) = a (.wire 769 8) ∧ a (.virt 8396) = a (.wire 769 9) ∧ a (.wire 41 71) = a (.wire 769 10) ∧ a (.wire 41 71) = a (.wire 769 12) ∧ a (.virt 8397) = a (.wire 769 13) ∧ a (.wire 41 71) = a (.wire 769 14) ∧ a (.wire 41 71) = a (.wire 769 16) ∧ a (.virt 8398) = a (.wire 769 17) ∧ a (.wire 41 71) = a (.wire 769 18) ∧ a (.wire 41 71) = a (.wire 769 20) ∧ a (.virt 8399) = a (.wire 769 21) ∧ a (.wire 41 71) = a (.wire 769 22) ∧ a (.wire 41 71) = a (.wire 769 24) ∧ a (.virt 8400) = a (.wire 769 25) ∧ a (.wire 41 71) = a (.wire 769 26) ∧ a (.wire 41 71) = a (.wire 769 28) ∧ a (.virt 8401) = a (.wire 769 29) ∧ a (.wire 41 71) = a (.wire 769 30) ∧ a (.wire 43 27) = a (.wire 769 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1483, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1483, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1484 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 8570) = a (.wire 769 33) ∧ a (.wire 43 27) = a (.wire 769 34) ∧ a (.wire 43 27) = a (.wire 769 36) ∧ a (.virt 8571) = a (.wire 769 37) ∧ a (.wire 43 27) = a (.wire 769 38) ∧ a (.wire 43 27) = a (.wire 769 40) ∧ a (.virt 8572) = a (.wire 769 41) ∧ a (.wire 43 27) = a (.wire 769 42) ∧ a (.wire 43 27) = a (.wire 769 44) ∧ a (.virt 8573) = a (.wire 769 45) ∧ a (.wire 43 27) = a (.wire 769 46) ∧ a (.wire 43 27) = a (.wire 769 48) ∧ a (.virt 8574) = a (.wire 769 49) ∧ a (.wire 43 27) = a (.wire 769 50) ∧ a (.wire 43 27) = a (.wire 769 52) ∧ a (.virt 8575) = a (.wire 769 53) ∧ a (.wire 43 27) = a (.wire 769 54) ∧ a (.wire 43 27) = a (.wire 769 56) ∧ a (.virt 8576) = a (.wire 769 57) ∧ a (.wire 43 27) = a (.wire 769 58) ∧ a (.wire 43 27) = a (.wire 769 60) ∧ a (.virt 8577) = a (.wire 769 61) ∧ a (.wire 43 27) = a (.wire 769 62) ∧ a (.wire 43 27) = a (.wire 769 64) ∧ a (.virt 8578) = a (.wire 769 65) ∧ a (.wire 43 27) = a (.wire 769 66) ∧ a (.wire 43 27) = a (.wire 769 68) ∧ a (.virt 8579) = a (.wire 769 69) ∧ a (.wire 43 27) = a (.wire 769 70) ∧ a (.wire 43 27) = a (.wire 769 72) ∧ a (.virt 8580) = a (.wire 769 73) ∧ a (.wire 43 27) = a (.wire 769 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1484, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1484, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1485 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 43 27) = a (.wire 769 76) ∧ a (.virt 8581) = a (.wire 769 77) ∧ a (.wire 43 27) = a (.wire 769 78) ∧ a (.wire 43 27) = a (.wire 770 0) ∧ a (.virt 8582) = a (.wire 770 1) ∧ a (.wire 43 27) = a (.wire 770 2) ∧ a (.wire 43 27) = a (.wire 770 4) ∧ a (.virt 8583) = a (.wire 770 5) ∧ a (.wire 43 27) = a (.wire 770 6) ∧ a (.wire 43 27) = a (.wire 770 8) ∧ a (.virt 8584) = a (.wire 770 9) ∧ a (.wire 43 27) = a (.wire 770 10) ∧ a (.wire 43 27) = a (.wire 770 12) ∧ a (.virt 8585) = a (.wire 770 13) ∧ a (.wire 43 27) = a (.wire 770 14) ∧ a (.wire 43 27) = a (.wire 770 16) ∧ a (.virt 8586) = a (.wire 770 17) ∧ a (.wire 43 27) = a (.wire 770 18) ∧ a (.wire 43 27) = a (.wire 770 20) ∧ a (.virt 8587) = a (.wire 770 21) ∧ a (.wire 43 27) = a (.wire 770 22) ∧ a (.wire 43 27) = a (.wire 770 24) ∧ a (.virt 8588) = a (.wire 770 25) ∧ a (.wire 43 27) = a (.wire 770 26) ∧ a (.wire 43 27) = a (.wire 770 28) ∧ a (.virt 8589) = a (.wire 770 29) ∧ a (.wire 43 27) = a (.wire 770 30) ∧ a (.wire 43 27) = a (.wire 770 32) ∧ a (.virt 8590) = a (.wire 770 33) ∧ a (.wire 43 27) = a (.wire 770 34) ∧ a (.wire 43 27) = a (.wire 770 36) ∧ a (.virt 8591) = a (.wire 770 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1485, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1485, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1486 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 43 27) = a (.wire 770 38) ∧ a (.wire 43 27) = a (.wire 770 40) ∧ a (.virt 8592) = a (.wire 770 41) ∧ a (.wire 43 27) = a (.wire 770 42) ∧ a (.wire 43 27) = a (.wire 770 44) ∧ a (.virt 8593) = a (.wire 770 45) ∧ a (.wire 43 27) = a (.wire 770 46) ∧ a (.wire 43 27) = a (.wire 770 48) ∧ a (.virt 8594) = a (.wire 770 49) ∧ a (.wire 43 27) = a (.wire 770 50) ∧ a (.wire 43 27) = a (.wire 770 52) ∧ a (.virt 8595) = a (.wire 770 53) ∧ a (.wire 43 27) = a (.wire 770 54) ∧ a (.wire 43 27) = a (.wire 770 56) ∧ a (.virt 8596) = a (.wire 770 57) ∧ a (.wire 43 27) = a (.wire 770 58) ∧ a (.wire 43 27) = a (.wire 770 60) ∧ a (.virt 8597) = a (.wire 770 61) ∧ a (.wire 43 27) = a (.wire 770 62) ∧ a (.wire 43 27) = a (.wire 770 64) ∧ a (.virt 8598) = a (.wire 770 65) ∧ a (.wire 43 27) = a (.wire 770 66) ∧ a (.wire 43 27) = a (.wire 770 68) ∧ a (.virt 8599) = a (.wire 770 69) ∧ a (.wire 43 27) = a (.wire 770 70) ∧ a (.wire 43 27) = a (.wire 770 72) ∧ a (.virt 8600) = a (.wire 770 73) ∧ a (.wire 43 27) = a (.wire 770 74) ∧ a (.wire 43 27) = a (.wire 770 76) ∧ a (.virt 8601) = a (.wire 770 77) ∧ a (.wire 43 27) = a (.wire 770 78) ∧ a (.wire 43 63) = a (.wire 771 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1486, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1486, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1487 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 8770) = a (.wire 771 1) ∧ a (.wire 43 63) = a (.wire 771 2) ∧ a (.wire 43 63) = a (.wire 771 4) ∧ a (.virt 8771) = a (.wire 771 5) ∧ a (.wire 43 63) = a (.wire 771 6) ∧ a (.wire 43 63) = a (.wire 771 8) ∧ a (.virt 8772) = a (.wire 771 9) ∧ a (.wire 43 63) = a (.wire 771 10) ∧ a (.wire 43 63) = a (.wire 771 12) ∧ a (.virt 8773) = a (.wire 771 13) ∧ a (.wire 43 63) = a (.wire 771 14) ∧ a (.wire 43 63) = a (.wire 771 16) ∧ a (.virt 8774) = a (.wire 771 17) ∧ a (.wire 43 63) = a (.wire 771 18) ∧ a (.wire 43 63) = a (.wire 771 20) ∧ a (.virt 8775) = a (.wire 771 21) ∧ a (.wire 43 63) = a (.wire 771 22) ∧ a (.wire 43 63) = a (.wire 771 24) ∧ a (.virt 8776) = a (.wire 771 25) ∧ a (.wire 43 63) = a (.wire 771 26) ∧ a (.wire 43 63) = a (.wire 771 28) ∧ a (.virt 8777) = a (.wire 771 29) ∧ a (.wire 43 63) = a (.wire 771 30) ∧ a (.wire 43 63) = a (.wire 771 32) ∧ a (.virt 8778) = a (.wire 771 33) ∧ a (.wire 43 63) = a (.wire 771 34) ∧ a (.wire 43 63) = a (.wire 771 36) ∧ a (.virt 8779) = a (.wire 771 37) ∧ a (.wire 43 63) = a (.wire 771 38) ∧ a (.wire 43 63) = a (.wire 771 40) ∧ a (.virt 8780) = a (.wire 771 41) ∧ a (.wire 43 63) = a (.wire 771 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1487, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1487, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1488 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 43 63) = a (.wire 771 44) ∧ a (.virt 8781) = a (.wire 771 45) ∧ a (.wire 43 63) = a (.wire 771 46) ∧ a (.wire 43 63) = a (.wire 771 48) ∧ a (.virt 8782) = a (.wire 771 49) ∧ a (.wire 43 63) = a (.wire 771 50) ∧ a (.wire 43 63) = a (.wire 771 52) ∧ a (.virt 8783) = a (.wire 771 53) ∧ a (.wire 43 63) = a (.wire 771 54) ∧ a (.wire 43 63) = a (.wire 771 56) ∧ a (.virt 8784) = a (.wire 771 57) ∧ a (.wire 43 63) = a (.wire 771 58) ∧ a (.wire 43 63) = a (.wire 771 60) ∧ a (.virt 8785) = a (.wire 771 61) ∧ a (.wire 43 63) = a (.wire 771 62) ∧ a (.wire 43 63) = a (.wire 771 64) ∧ a (.virt 8786) = a (.wire 771 65) ∧ a (.wire 43 63) = a (.wire 771 66) ∧ a (.wire 43 63) = a (.wire 771 68) ∧ a (.virt 8787) = a (.wire 771 69) ∧ a (.wire 43 63) = a (.wire 771 70) ∧ a (.wire 43 63) = a (.wire 771 72) ∧ a (.virt 8788) = a (.wire 771 73) ∧ a (.wire 43 63) = a (.wire 771 74) ∧ a (.wire 43 63) = a (.wire 771 76) ∧ a (.virt 8789) = a (.wire 771 77) ∧ a (.wire 43 63) = a (.wire 771 78) ∧ a (.wire 43 63) = a (.wire 772 0) ∧ a (.virt 8790) = a (.wire 772 1) ∧ a (.wire 43 63) = a (.wire 772 2) ∧ a (.wire 43 63) = a (.wire 772 4) ∧ a (.virt 8791) = a (.wire 772 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1488, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1488, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1489 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 43 63) = a (.wire 772 6) ∧ a (.wire 43 63) = a (.wire 772 8) ∧ a (.virt 8792) = a (.wire 772 9) ∧ a (.wire 43 63) = a (.wire 772 10) ∧ a (.wire 43 63) = a (.wire 772 12) ∧ a (.virt 8793) = a (.wire 772 13) ∧ a (.wire 43 63) = a (.wire 772 14) ∧ a (.wire 43 63) = a (.wire 772 16) ∧ a (.virt 8794) = a (.wire 772 17) ∧ a (.wire 43 63) = a (.wire 772 18) ∧ a (.wire 43 63) = a (.wire 772 20) ∧ a (.virt 8795) = a (.wire 772 21) ∧ a (.wire 43 63) = a (.wire 772 22) ∧ a (.wire 43 63) = a (.wire 772 24) ∧ a (.virt 8796) = a (.wire 772 25) ∧ a (.wire 43 63) = a (.wire 772 26) ∧ a (.wire 43 63) = a (.wire 772 28) ∧ a (.virt 8797) = a (.wire 772 29) ∧ a (.wire 43 63) = a (.wire 772 30) ∧ a (.wire 43 63) = a (.wire 772 32) ∧ a (.virt 8798) = a (.wire 772 33) ∧ a (.wire 43 63) = a (.wire 772 34) ∧ a (.wire 43 63) = a (.wire 772 36) ∧ a (.virt 8799) = a (.wire 772 37) ∧ a (.wire 43 63) = a (.wire 772 38) ∧ a (.wire 43 63) = a (.wire 772 40) ∧ a (.virt 8800) = a (.wire 772 41) ∧ a (.wire 43 63) = a (.wire 772 42) ∧ a (.wire 43 63) = a (.wire 772 44) ∧ a (.virt 8801) = a (.wire 772 45) ∧ a (.wire 43 63) = a (.wire 772 46) ∧ a (.wire 46 19) = a (.wire 772 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1489, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1489, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1490 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 8970) = a (.wire 772 49) ∧ a (.wire 46 19) = a (.wire 772 50) ∧ a (.wire 46 19) = a (.wire 772 52) ∧ a (.virt 8971) = a (.wire 772 53) ∧ a (.wire 46 19) = a (.wire 772 54) ∧ a (.wire 46 19) = a (.wire 772 56) ∧ a (.virt 8972) = a (.wire 772 57) ∧ a (.wire 46 19) = a (.wire 772 58) ∧ a (.wire 46 19) = a (.wire 772 60) ∧ a (.virt 8973) = a (.wire 772 61) ∧ a (.wire 46 19) = a (.wire 772 62) ∧ a (.wire 46 19) = a (.wire 772 64) ∧ a (.virt 8974) = a (.wire 772 65) ∧ a (.wire 46 19) = a (.wire 772 66) ∧ a (.wire 46 19) = a (.wire 772 68) ∧ a (.virt 8975) = a (.wire 772 69) ∧ a (.wire 46 19) = a (.wire 772 70) ∧ a (.wire 46 19) = a (.wire 772 72) ∧ a (.virt 8976) = a (.wire 772 73) ∧ a (.wire 46 19) = a (.wire 772 74) ∧ a (.wire 46 19) = a (.wire 772 76) ∧ a (.virt 8977) = a (.wire 772 77) ∧ a (.wire 46 19) = a (.wire 772 78) ∧ a (.wire 46 19) = a (.wire 773 0) ∧ a (.virt 8978) = a (.wire 773 1) ∧ a (.wire 46 19) = a (.wire 773 2) ∧ a (.wire 46 19) = a (.wire 773 4) ∧ a (.virt 8979) = a (.wire 773 5) ∧ a (.wire 46 19) = a (.wire 773 6) ∧ a (.wire 46 19) = a (.wire 773 8) ∧ a (.virt 8980) = a (.wire 773 9) ∧ a (.wire 46 19) = a (.wire 773 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1490, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1490, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1491 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 46 19) = a (.wire 773 12) ∧ a (.virt 8981) = a (.wire 773 13) ∧ a (.wire 46 19) = a (.wire 773 14) ∧ a (.wire 46 19) = a (.wire 773 16) ∧ a (.virt 8982) = a (.wire 773 17) ∧ a (.wire 46 19) = a (.wire 773 18) ∧ a (.wire 46 19) = a (.wire 773 20) ∧ a (.virt 8983) = a (.wire 773 21) ∧ a (.wire 46 19) = a (.wire 773 22) ∧ a (.wire 46 19) = a (.wire 773 24) ∧ a (.virt 8984) = a (.wire 773 25) ∧ a (.wire 46 19) = a (.wire 773 26) ∧ a (.wire 46 19) = a (.wire 773 28) ∧ a (.virt 8985) = a (.wire 773 29) ∧ a (.wire 46 19) = a (.wire 773 30) ∧ a (.wire 46 19) = a (.wire 773 32) ∧ a (.virt 8986) = a (.wire 773 33) ∧ a (.wire 46 19) = a (.wire 773 34) ∧ a (.wire 46 19) = a (.wire 773 36) ∧ a (.virt 8987) = a (.wire 773 37) ∧ a (.wire 46 19) = a (.wire 773 38) ∧ a (.wire 46 19) = a (.wire 773 40) ∧ a (.virt 8988) = a (.wire 773 41) ∧ a (.wire 46 19) = a (.wire 773 42) ∧ a (.wire 46 19) = a (.wire 773 44) ∧ a (.virt 8989) = a (.wire 773 45) ∧ a (.wire 46 19) = a (.wire 773 46) ∧ a (.wire 46 19) = a (.wire 773 48) ∧ a (.virt 8990) = a (.wire 773 49) ∧ a (.wire 46 19) = a (.wire 773 50) ∧ a (.wire 46 19) = a (.wire 773 52) ∧ a (.virt 8991) = a (.wire 773 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1491, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1491, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1492 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 46 19) = a (.wire 773 54) ∧ a (.wire 46 19) = a (.wire 773 56) ∧ a (.virt 8992) = a (.wire 773 57) ∧ a (.wire 46 19) = a (.wire 773 58) ∧ a (.wire 46 19) = a (.wire 773 60) ∧ a (.virt 8993) = a (.wire 773 61) ∧ a (.wire 46 19) = a (.wire 773 62) ∧ a (.wire 46 19) = a (.wire 773 64) ∧ a (.virt 8994) = a (.wire 773 65) ∧ a (.wire 46 19) = a (.wire 773 66) ∧ a (.wire 46 19) = a (.wire 773 68) ∧ a (.virt 8995) = a (.wire 773 69) ∧ a (.wire 46 19) = a (.wire 773 70) ∧ a (.wire 46 19) = a (.wire 773 72) ∧ a (.virt 8996) = a (.wire 773 73) ∧ a (.wire 46 19) = a (.wire 773 74) ∧ a (.wire 46 19) = a (.wire 773 76) ∧ a (.virt 8997) = a (.wire 773 77) ∧ a (.wire 46 19) = a (.wire 773 78) ∧ a (.wire 46 19) = a (.wire 774 0) ∧ a (.virt 8998) = a (.wire 774 1) ∧ a (.wire 46 19) = a (.wire 774 2) ∧ a (.wire 46 19) = a (.wire 774 4) ∧ a (.virt 8999) = a (.wire 774 5) ∧ a (.wire 46 19) = a (.wire 774 6) ∧ a (.wire 46 19) = a (.wire 774 8) ∧ a (.virt 9000) = a (.wire 774 9) ∧ a (.wire 46 19) = a (.wire 774 10) ∧ a (.wire 46 19) = a (.wire 774 12) ∧ a (.virt 9001) = a (.wire 774 13) ∧ a (.wire 46 19) = a (.wire 774 14) ∧ a (.wire 46 55) = a (.wire 774 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1492, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1492, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1493 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 9170) = a (.wire 774 17) ∧ a (.wire 46 55) = a (.wire 774 18) ∧ a (.wire 46 55) = a (.wire 774 20) ∧ a (.virt 9171) = a (.wire 774 21) ∧ a (.wire 46 55) = a (.wire 774 22) ∧ a (.wire 46 55) = a (.wire 774 24) ∧ a (.virt 9172) = a (.wire 774 25) ∧ a (.wire 46 55) = a (.wire 774 26) ∧ a (.wire 46 55) = a (.wire 774 28) ∧ a (.virt 9173) = a (.wire 774 29) ∧ a (.wire 46 55) = a (.wire 774 30) ∧ a (.wire 46 55) = a (.wire 774 32) ∧ a (.virt 9174) = a (.wire 774 33) ∧ a (.wire 46 55) = a (.wire 774 34) ∧ a (.wire 46 55) = a (.wire 774 36) ∧ a (.virt 9175) = a (.wire 774 37) ∧ a (.wire 46 55) = a (.wire 774 38) ∧ a (.wire 46 55) = a (.wire 774 40) ∧ a (.virt 9176) = a (.wire 774 41) ∧ a (.wire 46 55) = a (.wire 774 42) ∧ a (.wire 46 55) = a (.wire 774 44) ∧ a (.virt 9177) = a (.wire 774 45) ∧ a (.wire 46 55) = a (.wire 774 46) ∧ a (.wire 46 55) = a (.wire 774 48) ∧ a (.virt 9178) = a (.wire 774 49) ∧ a (.wire 46 55) = a (.wire 774 50) ∧ a (.wire 46 55) = a (.wire 774 52) ∧ a (.virt 9179) = a (.wire 774 53) ∧ a (.wire 46 55) = a (.wire 774 54) ∧ a (.wire 46 55) = a (.wire 774 56) ∧ a (.virt 9180) = a (.wire 774 57) ∧ a (.wire 46 55) = a (.wire 774 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1493, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1493, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1494 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 46 55) = a (.wire 774 60) ∧ a (.virt 9181) = a (.wire 774 61) ∧ a (.wire 46 55) = a (.wire 774 62) ∧ a (.wire 46 55) = a (.wire 774 64) ∧ a (.virt 9182) = a (.wire 774 65) ∧ a (.wire 46 55) = a (.wire 774 66) ∧ a (.wire 46 55) = a (.wire 774 68) ∧ a (.virt 9183) = a (.wire 774 69) ∧ a (.wire 46 55) = a (.wire 774 70) ∧ a (.wire 46 55) = a (.wire 774 72) ∧ a (.virt 9184) = a (.wire 774 73) ∧ a (.wire 46 55) = a (.wire 774 74) ∧ a (.wire 46 55) = a (.wire 774 76) ∧ a (.virt 9185) = a (.wire 774 77) ∧ a (.wire 46 55) = a (.wire 774 78) ∧ a (.wire 46 55) = a (.wire 775 0) ∧ a (.virt 9186) = a (.wire 775 1) ∧ a (.wire 46 55) = a (.wire 775 2) ∧ a (.wire 46 55) = a (.wire 775 4) ∧ a (.virt 9187) = a (.wire 775 5) ∧ a (.wire 46 55) = a (.wire 775 6) ∧ a (.wire 46 55) = a (.wire 775 8) ∧ a (.virt 9188) = a (.wire 775 9) ∧ a (.wire 46 55) = a (.wire 775 10) ∧ a (.wire 46 55) = a (.wire 775 12) ∧ a (.virt 9189) = a (.wire 775 13) ∧ a (.wire 46 55) = a (.wire 775 14) ∧ a (.wire 46 55) = a (.wire 775 16) ∧ a (.virt 9190) = a (.wire 775 17) ∧ a (.wire 46 55) = a (.wire 775 18) ∧ a (.wire 46 55) = a (.wire 775 20) ∧ a (.virt 9191) = a (.wire 775 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1494, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1494, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1495 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 46 55) = a (.wire 775 22) ∧ a (.wire 46 55) = a (.wire 775 24) ∧ a (.virt 9192) = a (.wire 775 25) ∧ a (.wire 46 55) = a (.wire 775 26) ∧ a (.wire 46 55) = a (.wire 775 28) ∧ a (.virt 9193) = a (.wire 775 29) ∧ a (.wire 46 55) = a (.wire 775 30) ∧ a (.wire 46 55) = a (.wire 775 32) ∧ a (.virt 9194) = a (.wire 775 33) ∧ a (.wire 46 55) = a (.wire 775 34) ∧ a (.wire 46 55) = a (.wire 775 36) ∧ a (.virt 9195) = a (.wire 775 37) ∧ a (.wire 46 55) = a (.wire 775 38) ∧ a (.wire 46 55) = a (.wire 775 40) ∧ a (.virt 9196) = a (.wire 775 41) ∧ a (.wire 46 55) = a (.wire 775 42) ∧ a (.wire 46 55) = a (.wire 775 44) ∧ a (.virt 9197) = a (.wire 775 45) ∧ a (.wire 46 55) = a (.wire 775 46) ∧ a (.wire 46 55) = a (.wire 775 48) ∧ a (.virt 9198) = a (.wire 775 49) ∧ a (.wire 46 55) = a (.wire 775 50) ∧ a (.wire 46 55) = a (.wire 775 52) ∧ a (.virt 9199) = a (.wire 775 53) ∧ a (.wire 46 55) = a (.wire 775 54) ∧ a (.wire 46 55) = a (.wire 775 56) ∧ a (.virt 9200) = a (.wire 775 57) ∧ a (.wire 46 55) = a (.wire 775 58) ∧ a (.wire 46 55) = a (.wire 775 60) ∧ a (.virt 9201) = a (.wire 775 61) ∧ a (.wire 46 55) = a (.wire 775 62) ∧ a (.wire 48 11) = a (.wire 775 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1495, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1495, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1496 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 9370) = a (.wire 775 65) ∧ a (.wire 48 11) = a (.wire 775 66) ∧ a (.wire 48 11) = a (.wire 775 68) ∧ a (.virt 9371) = a (.wire 775 69) ∧ a (.wire 48 11) = a (.wire 775 70) ∧ a (.wire 48 11) = a (.wire 775 72) ∧ a (.virt 9372) = a (.wire 775 73) ∧ a (.wire 48 11) = a (.wire 775 74) ∧ a (.wire 48 11) = a (.wire 775 76) ∧ a (.virt 9373) = a (.wire 775 77) ∧ a (.wire 48 11) = a (.wire 775 78) ∧ a (.wire 48 11) = a (.wire 776 0) ∧ a (.virt 9374) = a (.wire 776 1) ∧ a (.wire 48 11) = a (.wire 776 2) ∧ a (.wire 48 11) = a (.wire 776 4) ∧ a (.virt 9375) = a (.wire 776 5) ∧ a (.wire 48 11) = a (.wire 776 6) ∧ a (.wire 48 11) = a (.wire 776 8) ∧ a (.virt 9376) = a (.wire 776 9) ∧ a (.wire 48 11) = a (.wire 776 10) ∧ a (.wire 48 11) = a (.wire 776 12) ∧ a (.virt 9377) = a (.wire 776 13) ∧ a (.wire 48 11) = a (.wire 776 14) ∧ a (.wire 48 11) = a (.wire 776 16) ∧ a (.virt 9378) = a (.wire 776 17) ∧ a (.wire 48 11) = a (.wire 776 18) ∧ a (.wire 48 11) = a (.wire 776 20) ∧ a (.virt 9379) = a (.wire 776 21) ∧ a (.wire 48 11) = a (.wire 776 22) ∧ a (.wire 48 11) = a (.wire 776 24) ∧ a (.virt 9380) = a (.wire 776 25) ∧ a (.wire 48 11) = a (.wire 776 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1496, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1496, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1497 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 48 11) = a (.wire 776 28) ∧ a (.virt 9381) = a (.wire 776 29) ∧ a (.wire 48 11) = a (.wire 776 30) ∧ a (.wire 48 11) = a (.wire 776 32) ∧ a (.virt 9382) = a (.wire 776 33) ∧ a (.wire 48 11) = a (.wire 776 34) ∧ a (.wire 48 11) = a (.wire 776 36) ∧ a (.virt 9383) = a (.wire 776 37) ∧ a (.wire 48 11) = a (.wire 776 38) ∧ a (.wire 48 11) = a (.wire 776 40) ∧ a (.virt 9384) = a (.wire 776 41) ∧ a (.wire 48 11) = a (.wire 776 42) ∧ a (.wire 48 11) = a (.wire 776 44) ∧ a (.virt 9385) = a (.wire 776 45) ∧ a (.wire 48 11) = a (.wire 776 46) ∧ a (.wire 48 11) = a (.wire 776 48) ∧ a (.virt 9386) = a (.wire 776 49) ∧ a (.wire 48 11) = a (.wire 776 50) ∧ a (.wire 48 11) = a (.wire 776 52) ∧ a (.virt 9387) = a (.wire 776 53) ∧ a (.wire 48 11) = a (.wire 776 54) ∧ a (.wire 48 11) = a (.wire 776 56) ∧ a (.virt 9388) = a (.wire 776 57) ∧ a (.wire 48 11) = a (.wire 776 58) ∧ a (.wire 48 11) = a (.wire 776 60) ∧ a (.virt 9389) = a (.wire 776 61) ∧ a (.wire 48 11) = a (.wire 776 62) ∧ a (.wire 48 11) = a (.wire 776 64) ∧ a (.virt 9390) = a (.wire 776 65) ∧ a (.wire 48 11) = a (.wire 776 66) ∧ a (.wire 48 11) = a (.wire 776 68) ∧ a (.virt 9391) = a (.wire 776 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1497, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1497, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1498 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 48 11) = a (.wire 776 70) ∧ a (.wire 48 11) = a (.wire 776 72) ∧ a (.virt 9392) = a (.wire 776 73) ∧ a (.wire 48 11) = a (.wire 776 74) ∧ a (.wire 48 11) = a (.wire 776 76) ∧ a (.virt 9393) = a (.wire 776 77) ∧ a (.wire 48 11) = a (.wire 776 78) ∧ a (.wire 48 11) = a (.wire 777 0) ∧ a (.virt 9394) = a (.wire 777 1) ∧ a (.wire 48 11) = a (.wire 777 2) ∧ a (.wire 48 11) = a (.wire 777 4) ∧ a (.virt 9395) = a (.wire 777 5) ∧ a (.wire 48 11) = a (.wire 777 6) ∧ a (.wire 48 11) = a (.wire 777 8) ∧ a (.virt 9396) = a (.wire 777 9) ∧ a (.wire 48 11) = a (.wire 777 10) ∧ a (.wire 48 11) = a (.wire 777 12) ∧ a (.virt 9397) = a (.wire 777 13) ∧ a (.wire 48 11) = a (.wire 777 14) ∧ a (.wire 48 11) = a (.wire 777 16) ∧ a (.virt 9398) = a (.wire 777 17) ∧ a (.wire 48 11) = a (.wire 777 18) ∧ a (.wire 48 11) = a (.wire 777 20) ∧ a (.virt 9399) = a (.wire 777 21) ∧ a (.wire 48 11) = a (.wire 777 22) ∧ a (.wire 48 11) = a (.wire 777 24) ∧ a (.virt 9400) = a (.wire 777 25) ∧ a (.wire 48 11) = a (.wire 777 26) ∧ a (.wire 48 11) = a (.wire 777 28) ∧ a (.virt 9401) = a (.wire 777 29) ∧ a (.wire 48 11) = a (.wire 777 30) ∧ a (.wire 48 47) = a (.wire 777 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1498, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1498, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1499 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 9570) = a (.wire 777 33) ∧ a (.wire 48 47) = a (.wire 777 34) ∧ a (.wire 48 47) = a (.wire 777 36) ∧ a (.virt 9571) = a (.wire 777 37) ∧ a (.wire 48 47) = a (.wire 777 38) ∧ a (.wire 48 47) = a (.wire 777 40) ∧ a (.virt 9572) = a (.wire 777 41) ∧ a (.wire 48 47) = a (.wire 777 42) ∧ a (.wire 48 47) = a (.wire 777 44) ∧ a (.virt 9573) = a (.wire 777 45) ∧ a (.wire 48 47) = a (.wire 777 46) ∧ a (.wire 48 47) = a (.wire 777 48) ∧ a (.virt 9574) = a (.wire 777 49) ∧ a (.wire 48 47) = a (.wire 777 50) ∧ a (.wire 48 47) = a (.wire 777 52) ∧ a (.virt 9575) = a (.wire 777 53) ∧ a (.wire 48 47) = a (.wire 777 54) ∧ a (.wire 48 47) = a (.wire 777 56) ∧ a (.virt 9576) = a (.wire 777 57) ∧ a (.wire 48 47) = a (.wire 777 58) ∧ a (.wire 48 47) = a (.wire 777 60) ∧ a (.virt 9577) = a (.wire 777 61) ∧ a (.wire 48 47) = a (.wire 777 62) ∧ a (.wire 48 47) = a (.wire 777 64) ∧ a (.virt 9578) = a (.wire 777 65) ∧ a (.wire 48 47) = a (.wire 777 66) ∧ a (.wire 48 47) = a (.wire 777 68) ∧ a (.virt 9579) = a (.wire 777 69) ∧ a (.wire 48 47) = a (.wire 777 70) ∧ a (.wire 48 47) = a (.wire 777 72) ∧ a (.virt 9580) = a (.wire 777 73) ∧ a (.wire 48 47) = a (.wire 777 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1499, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1499, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1500 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 48 47) = a (.wire 777 76) ∧ a (.virt 9581) = a (.wire 777 77) ∧ a (.wire 48 47) = a (.wire 777 78) ∧ a (.wire 48 47) = a (.wire 778 0) ∧ a (.virt 9582) = a (.wire 778 1) ∧ a (.wire 48 47) = a (.wire 778 2) ∧ a (.wire 48 47) = a (.wire 778 4) ∧ a (.virt 9583) = a (.wire 778 5) ∧ a (.wire 48 47) = a (.wire 778 6) ∧ a (.wire 48 47) = a (.wire 778 8) ∧ a (.virt 9584) = a (.wire 778 9) ∧ a (.wire 48 47) = a (.wire 778 10) ∧ a (.wire 48 47) = a (.wire 778 12) ∧ a (.virt 9585) = a (.wire 778 13) ∧ a (.wire 48 47) = a (.wire 778 14) ∧ a (.wire 48 47) = a (.wire 778 16) ∧ a (.virt 9586) = a (.wire 778 17) ∧ a (.wire 48 47) = a (.wire 778 18) ∧ a (.wire 48 47) = a (.wire 778 20) ∧ a (.virt 9587) = a (.wire 778 21) ∧ a (.wire 48 47) = a (.wire 778 22) ∧ a (.wire 48 47) = a (.wire 778 24) ∧ a (.virt 9588) = a (.wire 778 25) ∧ a (.wire 48 47) = a (.wire 778 26) ∧ a (.wire 48 47) = a (.wire 778 28) ∧ a (.virt 9589) = a (.wire 778 29) ∧ a (.wire 48 47) = a (.wire 778 30) ∧ a (.wire 48 47) = a (.wire 778 32) ∧ a (.virt 9590) = a (.wire 778 33) ∧ a (.wire 48 47) = a (.wire 778 34) ∧ a (.wire 48 47) = a (.wire 778 36) ∧ a (.virt 9591) = a (.wire 778 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1500, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1500, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1501 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 48 47) = a (.wire 778 38) ∧ a (.wire 48 47) = a (.wire 778 40) ∧ a (.virt 9592) = a (.wire 778 41) ∧ a (.wire 48 47) = a (.wire 778 42) ∧ a (.wire 48 47) = a (.wire 778 44) ∧ a (.virt 9593) = a (.wire 778 45) ∧ a (.wire 48 47) = a (.wire 778 46) ∧ a (.wire 48 47) = a (.wire 778 48) ∧ a (.virt 9594) = a (.wire 778 49) ∧ a (.wire 48 47) = a (.wire 778 50) ∧ a (.wire 48 47) = a (.wire 778 52) ∧ a (.virt 9595) = a (.wire 778 53) ∧ a (.wire 48 47) = a (.wire 778 54) ∧ a (.wire 48 47) = a (.wire 778 56) ∧ a (.virt 9596) = a (.wire 778 57) ∧ a (.wire 48 47) = a (.wire 778 58) ∧ a (.wire 48 47) = a (.wire 778 60) ∧ a (.virt 9597) = a (.wire 778 61) ∧ a (.wire 48 47) = a (.wire 778 62) ∧ a (.wire 48 47) = a (.wire 778 64) ∧ a (.virt 9598) = a (.wire 778 65) ∧ a (.wire 48 47) = a (.wire 778 66) ∧ a (.wire 48 47) = a (.wire 778 68) ∧ a (.virt 9599) = a (.wire 778 69) ∧ a (.wire 48 47) = a (.wire 778 70) ∧ a (.wire 48 47) = a (.wire 778 72) ∧ a (.virt 9600) = a (.wire 778 73) ∧ a (.wire 48 47) = a (.wire 778 74) ∧ a (.wire 48 47) = a (.wire 778 76) ∧ a (.virt 9601) = a (.wire 778 77) ∧ a (.wire 48 47) = a (.wire 778 78) ∧ a (.wire 50 3) = a (.wire 779 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1501, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1501, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1502 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 9770) = a (.wire 779 1) ∧ a (.wire 50 3) = a (.wire 779 2) ∧ a (.wire 50 3) = a (.wire 779 4) ∧ a (.virt 9771) = a (.wire 779 5) ∧ a (.wire 50 3) = a (.wire 779 6) ∧ a (.wire 50 3) = a (.wire 779 8) ∧ a (.virt 9772) = a (.wire 779 9) ∧ a (.wire 50 3) = a (.wire 779 10) ∧ a (.wire 50 3) = a (.wire 779 12) ∧ a (.virt 9773) = a (.wire 779 13) ∧ a (.wire 50 3) = a (.wire 779 14) ∧ a (.wire 50 3) = a (.wire 779 16) ∧ a (.virt 9774) = a (.wire 779 17) ∧ a (.wire 50 3) = a (.wire 779 18) ∧ a (.wire 50 3) = a (.wire 779 20) ∧ a (.virt 9775) = a (.wire 779 21) ∧ a (.wire 50 3) = a (.wire 779 22) ∧ a (.wire 50 3) = a (.wire 779 24) ∧ a (.virt 9776) = a (.wire 779 25) ∧ a (.wire 50 3) = a (.wire 779 26) ∧ a (.wire 50 3) = a (.wire 779 28) ∧ a (.virt 9777) = a (.wire 779 29) ∧ a (.wire 50 3) = a (.wire 779 30) ∧ a (.wire 50 3) = a (.wire 779 32) ∧ a (.virt 9778) = a (.wire 779 33) ∧ a (.wire 50 3) = a (.wire 779 34) ∧ a (.wire 50 3) = a (.wire 779 36) ∧ a (.virt 9779) = a (.wire 779 37) ∧ a (.wire 50 3) = a (.wire 779 38) ∧ a (.wire 50 3) = a (.wire 779 40) ∧ a (.virt 9780) = a (.wire 779 41) ∧ a (.wire 50 3) = a (.wire 779 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1502, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1502, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1503 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 50 3) = a (.wire 779 44) ∧ a (.virt 9781) = a (.wire 779 45) ∧ a (.wire 50 3) = a (.wire 779 46) ∧ a (.wire 50 3) = a (.wire 779 48) ∧ a (.virt 9782) = a (.wire 779 49) ∧ a (.wire 50 3) = a (.wire 779 50) ∧ a (.wire 50 3) = a (.wire 779 52) ∧ a (.virt 9783) = a (.wire 779 53) ∧ a (.wire 50 3) = a (.wire 779 54) ∧ a (.wire 50 3) = a (.wire 779 56) ∧ a (.virt 9784) = a (.wire 779 57) ∧ a (.wire 50 3) = a (.wire 779 58) ∧ a (.wire 50 3) = a (.wire 779 60) ∧ a (.virt 9785) = a (.wire 779 61) ∧ a (.wire 50 3) = a (.wire 779 62) ∧ a (.wire 50 3) = a (.wire 779 64) ∧ a (.virt 9786) = a (.wire 779 65) ∧ a (.wire 50 3) = a (.wire 779 66) ∧ a (.wire 50 3) = a (.wire 779 68) ∧ a (.virt 9787) = a (.wire 779 69) ∧ a (.wire 50 3) = a (.wire 779 70) ∧ a (.wire 50 3) = a (.wire 779 72) ∧ a (.virt 9788) = a (.wire 779 73) ∧ a (.wire 50 3) = a (.wire 779 74) ∧ a (.wire 50 3) = a (.wire 779 76) ∧ a (.virt 9789) = a (.wire 779 77) ∧ a (.wire 50 3) = a (.wire 779 78) ∧ a (.wire 50 3) = a (.wire 780 0) ∧ a (.virt 9790) = a (.wire 780 1) ∧ a (.wire 50 3) = a (.wire 780 2) ∧ a (.wire 50 3) = a (.wire 780 4) ∧ a (.virt 9791) = a (.wire 780 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1503, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1503, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1504 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 50 3) = a (.wire 780 6) ∧ a (.wire 50 3) = a (.wire 780 8) ∧ a (.virt 9792) = a (.wire 780 9) ∧ a (.wire 50 3) = a (.wire 780 10) ∧ a (.wire 50 3) = a (.wire 780 12) ∧ a (.virt 9793) = a (.wire 780 13) ∧ a (.wire 50 3) = a (.wire 780 14) ∧ a (.wire 50 3) = a (.wire 780 16) ∧ a (.virt 9794) = a (.wire 780 17) ∧ a (.wire 50 3) = a (.wire 780 18) ∧ a (.wire 50 3) = a (.wire 780 20) ∧ a (.virt 9795) = a (.wire 780 21) ∧ a (.wire 50 3) = a (.wire 780 22) ∧ a (.wire 50 3) = a (.wire 780 24) ∧ a (.virt 9796) = a (.wire 780 25) ∧ a (.wire 50 3) = a (.wire 780 26) ∧ a (.wire 50 3) = a (.wire 780 28) ∧ a (.virt 9797) = a (.wire 780 29) ∧ a (.wire 50 3) = a (.wire 780 30) ∧ a (.wire 50 3) = a (.wire 780 32) ∧ a (.virt 9798) = a (.wire 780 33) ∧ a (.wire 50 3) = a (.wire 780 34) ∧ a (.wire 50 3) = a (.wire 780 36) ∧ a (.virt 9799) = a (.wire 780 37) ∧ a (.wire 50 3) = a (.wire 780 38) ∧ a (.wire 50 3) = a (.wire 780 40) ∧ a (.virt 9800) = a (.wire 780 41) ∧ a (.wire 50 3) = a (.wire 780 42) ∧ a (.wire 50 3) = a (.wire 780 44) ∧ a (.virt 9801) = a (.wire 780 45) ∧ a (.wire 50 3) = a (.wire 780 46) ∧ a (.wire 50 39) = a (.wire 780 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1504, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1504, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1505 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 9970) = a (.wire 780 49) ∧ a (.wire 50 39) = a (.wire 780 50) ∧ a (.wire 50 39) = a (.wire 780 52) ∧ a (.virt 9971) = a (.wire 780 53) ∧ a (.wire 50 39) = a (.wire 780 54) ∧ a (.wire 50 39) = a (.wire 780 56) ∧ a (.virt 9972) = a (.wire 780 57) ∧ a (.wire 50 39) = a (.wire 780 58) ∧ a (.wire 50 39) = a (.wire 780 60) ∧ a (.virt 9973) = a (.wire 780 61) ∧ a (.wire 50 39) = a (.wire 780 62) ∧ a (.wire 50 39) = a (.wire 780 64) ∧ a (.virt 9974) = a (.wire 780 65) ∧ a (.wire 50 39) = a (.wire 780 66) ∧ a (.wire 50 39) = a (.wire 780 68) ∧ a (.virt 9975) = a (.wire 780 69) ∧ a (.wire 50 39) = a (.wire 780 70) ∧ a (.wire 50 39) = a (.wire 780 72) ∧ a (.virt 9976) = a (.wire 780 73) ∧ a (.wire 50 39) = a (.wire 780 74) ∧ a (.wire 50 39) = a (.wire 780 76) ∧ a (.virt 9977) = a (.wire 780 77) ∧ a (.wire 50 39) = a (.wire 780 78) ∧ a (.wire 50 39) = a (.wire 781 0) ∧ a (.virt 9978) = a (.wire 781 1) ∧ a (.wire 50 39) = a (.wire 781 2) ∧ a (.wire 50 39) = a (.wire 781 4) ∧ a (.virt 9979) = a (.wire 781 5) ∧ a (.wire 50 39) = a (.wire 781 6) ∧ a (.wire 50 39) = a (.wire 781 8) ∧ a (.virt 9980) = a (.wire 781 9) ∧ a (.wire 50 39) = a (.wire 781 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1505, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1505, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1506 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 50 39) = a (.wire 781 12) ∧ a (.virt 9981) = a (.wire 781 13) ∧ a (.wire 50 39) = a (.wire 781 14) ∧ a (.wire 50 39) = a (.wire 781 16) ∧ a (.virt 9982) = a (.wire 781 17) ∧ a (.wire 50 39) = a (.wire 781 18) ∧ a (.wire 50 39) = a (.wire 781 20) ∧ a (.virt 9983) = a (.wire 781 21) ∧ a (.wire 50 39) = a (.wire 781 22) ∧ a (.wire 50 39) = a (.wire 781 24) ∧ a (.virt 9984) = a (.wire 781 25) ∧ a (.wire 50 39) = a (.wire 781 26) ∧ a (.wire 50 39) = a (.wire 781 28) ∧ a (.virt 9985) = a (.wire 781 29) ∧ a (.wire 50 39) = a (.wire 781 30) ∧ a (.wire 50 39) = a (.wire 781 32) ∧ a (.virt 9986) = a (.wire 781 33) ∧ a (.wire 50 39) = a (.wire 781 34) ∧ a (.wire 50 39) = a (.wire 781 36) ∧ a (.virt 9987) = a (.wire 781 37) ∧ a (.wire 50 39) = a (.wire 781 38) ∧ a (.wire 50 39) = a (.wire 781 40) ∧ a (.virt 9988) = a (.wire 781 41) ∧ a (.wire 50 39) = a (.wire 781 42) ∧ a (.wire 50 39) = a (.wire 781 44) ∧ a (.virt 9989) = a (.wire 781 45) ∧ a (.wire 50 39) = a (.wire 781 46) ∧ a (.wire 50 39) = a (.wire 781 48) ∧ a (.virt 9990) = a (.wire 781 49) ∧ a (.wire 50 39) = a (.wire 781 50) ∧ a (.wire 50 39) = a (.wire 781 52) ∧ a (.virt 9991) = a (.wire 781 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1506, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1506, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1507 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 50 39) = a (.wire 781 54) ∧ a (.wire 50 39) = a (.wire 781 56) ∧ a (.virt 9992) = a (.wire 781 57) ∧ a (.wire 50 39) = a (.wire 781 58) ∧ a (.wire 50 39) = a (.wire 781 60) ∧ a (.virt 9993) = a (.wire 781 61) ∧ a (.wire 50 39) = a (.wire 781 62) ∧ a (.wire 50 39) = a (.wire 781 64) ∧ a (.virt 9994) = a (.wire 781 65) ∧ a (.wire 50 39) = a (.wire 781 66) ∧ a (.wire 50 39) = a (.wire 781 68) ∧ a (.virt 9995) = a (.wire 781 69) ∧ a (.wire 50 39) = a (.wire 781 70) ∧ a (.wire 50 39) = a (.wire 781 72) ∧ a (.virt 9996) = a (.wire 781 73) ∧ a (.wire 50 39) = a (.wire 781 74) ∧ a (.wire 50 39) = a (.wire 781 76) ∧ a (.virt 9997) = a (.wire 781 77) ∧ a (.wire 50 39) = a (.wire 781 78) ∧ a (.wire 50 39) = a (.wire 782 0) ∧ a (.virt 9998) = a (.wire 782 1) ∧ a (.wire 50 39) = a (.wire 782 2) ∧ a (.wire 50 39) = a (.wire 782 4) ∧ a (.virt 9999) = a (.wire 782 5) ∧ a (.wire 50 39) = a (.wire 782 6) ∧ a (.wire 50 39) = a (.wire 782 8) ∧ a (.virt 10000) = a (.wire 782 9) ∧ a (.wire 50 39) = a (.wire 782 10) ∧ a (.wire 50 39) = a (.wire 782 12) ∧ a (.virt 10001) = a (.wire 782 13) ∧ a (.wire 50 39) = a (.wire 782 14) ∧ a (.wire 50 75) = a (.wire 782 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1507, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1507, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1508 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 10170) = a (.wire 782 17) ∧ a (.wire 50 75) = a (.wire 782 18) ∧ a (.wire 50 75) = a (.wire 782 20) ∧ a (.virt 10171) = a (.wire 782 21) ∧ a (.wire 50 75) = a (.wire 782 22) ∧ a (.wire 50 75) = a (.wire 782 24) ∧ a (.virt 10172) = a (.wire 782 25) ∧ a (.wire 50 75) = a (.wire 782 26) ∧ a (.wire 50 75) = a (.wire 782 28) ∧ a (.virt 10173) = a (.wire 782 29) ∧ a (.wire 50 75) = a (.wire 782 30) ∧ a (.wire 50 75) = a (.wire 782 32) ∧ a (.virt 10174) = a (.wire 782 33) ∧ a (.wire 50 75) = a (.wire 782 34) ∧ a (.wire 50 75) = a (.wire 782 36) ∧ a (.virt 10175) = a (.wire 782 37) ∧ a (.wire 50 75) = a (.wire 782 38) ∧ a (.wire 50 75) = a (.wire 782 40) ∧ a (.virt 10176) = a (.wire 782 41) ∧ a (.wire 50 75) = a (.wire 782 42) ∧ a (.wire 50 75) = a (.wire 782 44) ∧ a (.virt 10177) = a (.wire 782 45) ∧ a (.wire 50 75) = a (.wire 782 46) ∧ a (.wire 50 75) = a (.wire 782 48) ∧ a (.virt 10178) = a (.wire 782 49) ∧ a (.wire 50 75) = a (.wire 782 50) ∧ a (.wire 50 75) = a (.wire 782 52) ∧ a (.virt 10179) = a (.wire 782 53) ∧ a (.wire 50 75) = a (.wire 782 54) ∧ a (.wire 50 75) = a (.wire 782 56) ∧ a (.virt 10180) = a (.wire 782 57) ∧ a (.wire 50 75) = a (.wire 782 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1508, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1508, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1509 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 50 75) = a (.wire 782 60) ∧ a (.virt 10181) = a (.wire 782 61) ∧ a (.wire 50 75) = a (.wire 782 62) ∧ a (.wire 50 75) = a (.wire 782 64) ∧ a (.virt 10182) = a (.wire 782 65) ∧ a (.wire 50 75) = a (.wire 782 66) ∧ a (.wire 50 75) = a (.wire 782 68) ∧ a (.virt 10183) = a (.wire 782 69) ∧ a (.wire 50 75) = a (.wire 782 70) ∧ a (.wire 50 75) = a (.wire 782 72) ∧ a (.virt 10184) = a (.wire 782 73) ∧ a (.wire 50 75) = a (.wire 782 74) ∧ a (.wire 50 75) = a (.wire 782 76) ∧ a (.virt 10185) = a (.wire 782 77) ∧ a (.wire 50 75) = a (.wire 782 78) ∧ a (.wire 50 75) = a (.wire 783 0) ∧ a (.virt 10186) = a (.wire 783 1) ∧ a (.wire 50 75) = a (.wire 783 2) ∧ a (.wire 50 75) = a (.wire 783 4) ∧ a (.virt 10187) = a (.wire 783 5) ∧ a (.wire 50 75) = a (.wire 783 6) ∧ a (.wire 50 75) = a (.wire 783 8) ∧ a (.virt 10188) = a (.wire 783 9) ∧ a (.wire 50 75) = a (.wire 783 10) ∧ a (.wire 50 75) = a (.wire 783 12) ∧ a (.virt 10189) = a (.wire 783 13) ∧ a (.wire 50 75) = a (.wire 783 14) ∧ a (.wire 50 75) = a (.wire 783 16) ∧ a (.virt 10190) = a (.wire 783 17) ∧ a (.wire 50 75) = a (.wire 783 18) ∧ a (.wire 50 75) = a (.wire 783 20) ∧ a (.virt 10191) = a (.wire 783 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1509, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1509, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1510 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 50 75) = a (.wire 783 22) ∧ a (.wire 50 75) = a (.wire 783 24) ∧ a (.virt 10192) = a (.wire 783 25) ∧ a (.wire 50 75) = a (.wire 783 26) ∧ a (.wire 50 75) = a (.wire 783 28) ∧ a (.virt 10193) = a (.wire 783 29) ∧ a (.wire 50 75) = a (.wire 783 30) ∧ a (.wire 50 75) = a (.wire 783 32) ∧ a (.virt 10194) = a (.wire 783 33) ∧ a (.wire 50 75) = a (.wire 783 34) ∧ a (.wire 50 75) = a (.wire 783 36) ∧ a (.virt 10195) = a (.wire 783 37) ∧ a (.wire 50 75) = a (.wire 783 38) ∧ a (.wire 50 75) = a (.wire 783 40) ∧ a (.virt 10196) = a (.wire 783 41) ∧ a (.wire 50 75) = a (.wire 783 42) ∧ a (.wire 50 75) = a (.wire 783 44) ∧ a (.virt 10197) = a (.wire 783 45) ∧ a (.wire 50 75) = a (.wire 783 46) ∧ a (.wire 50 75) = a (.wire 783 48) ∧ a (.virt 10198) = a (.wire 783 49) ∧ a (.wire 50 75) = a (.wire 783 50) ∧ a (.wire 50 75) = a (.wire 783 52) ∧ a (.virt 10199) = a (.wire 783 53) ∧ a (.wire 50 75) = a (.wire 783 54) ∧ a (.wire 50 75) = a (.wire 783 56) ∧ a (.virt 10200) = a (.wire 783 57) ∧ a (.wire 50 75) = a (.wire 783 58) ∧ a (.wire 50 75) = a (.wire 783 60) ∧ a (.virt 10201) = a (.wire 783 61) ∧ a (.wire 50 75) = a (.wire 783 62) ∧ a (.wire 52 31) = a (.wire 783 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1510, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1510, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1511 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 10370) = a (.wire 783 65) ∧ a (.wire 52 31) = a (.wire 783 66) ∧ a (.wire 52 31) = a (.wire 783 68) ∧ a (.virt 10371) = a (.wire 783 69) ∧ a (.wire 52 31) = a (.wire 783 70) ∧ a (.wire 52 31) = a (.wire 783 72) ∧ a (.virt 10372) = a (.wire 783 73) ∧ a (.wire 52 31) = a (.wire 783 74) ∧ a (.wire 52 31) = a (.wire 783 76) ∧ a (.virt 10373) = a (.wire 783 77) ∧ a (.wire 52 31) = a (.wire 783 78) ∧ a (.wire 52 31) = a (.wire 784 0) ∧ a (.virt 10374) = a (.wire 784 1) ∧ a (.wire 52 31) = a (.wire 784 2) ∧ a (.wire 52 31) = a (.wire 784 4) ∧ a (.virt 10375) = a (.wire 784 5) ∧ a (.wire 52 31) = a (.wire 784 6) ∧ a (.wire 52 31) = a (.wire 784 8) ∧ a (.virt 10376) = a (.wire 784 9) ∧ a (.wire 52 31) = a (.wire 784 10) ∧ a (.wire 52 31) = a (.wire 784 12) ∧ a (.virt 10377) = a (.wire 784 13) ∧ a (.wire 52 31) = a (.wire 784 14) ∧ a (.wire 52 31) = a (.wire 784 16) ∧ a (.virt 10378) = a (.wire 784 17) ∧ a (.wire 52 31) = a (.wire 784 18) ∧ a (.wire 52 31) = a (.wire 784 20) ∧ a (.virt 10379) = a (.wire 784 21) ∧ a (.wire 52 31) = a (.wire 784 22) ∧ a (.wire 52 31) = a (.wire 784 24) ∧ a (.virt 10380) = a (.wire 784 25) ∧ a (.wire 52 31) = a (.wire 784 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1511, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1511, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1512 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 52 31) = a (.wire 784 28) ∧ a (.virt 10381) = a (.wire 784 29) ∧ a (.wire 52 31) = a (.wire 784 30) ∧ a (.wire 52 31) = a (.wire 784 32) ∧ a (.virt 10382) = a (.wire 784 33) ∧ a (.wire 52 31) = a (.wire 784 34) ∧ a (.wire 52 31) = a (.wire 784 36) ∧ a (.virt 10383) = a (.wire 784 37) ∧ a (.wire 52 31) = a (.wire 784 38) ∧ a (.wire 52 31) = a (.wire 784 40) ∧ a (.virt 10384) = a (.wire 784 41) ∧ a (.wire 52 31) = a (.wire 784 42) ∧ a (.wire 52 31) = a (.wire 784 44) ∧ a (.virt 10385) = a (.wire 784 45) ∧ a (.wire 52 31) = a (.wire 784 46) ∧ a (.wire 52 31) = a (.wire 784 48) ∧ a (.virt 10386) = a (.wire 784 49) ∧ a (.wire 52 31) = a (.wire 784 50) ∧ a (.wire 52 31) = a (.wire 784 52) ∧ a (.virt 10387) = a (.wire 784 53) ∧ a (.wire 52 31) = a (.wire 784 54) ∧ a (.wire 52 31) = a (.wire 784 56) ∧ a (.virt 10388) = a (.wire 784 57) ∧ a (.wire 52 31) = a (.wire 784 58) ∧ a (.wire 52 31) = a (.wire 784 60) ∧ a (.virt 10389) = a (.wire 784 61) ∧ a (.wire 52 31) = a (.wire 784 62) ∧ a (.wire 52 31) = a (.wire 784 64) ∧ a (.virt 10390) = a (.wire 784 65) ∧ a (.wire 52 31) = a (.wire 784 66) ∧ a (.wire 52 31) = a (.wire 784 68) ∧ a (.virt 10391) = a (.wire 784 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1512, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1512, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1513 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 52 31) = a (.wire 784 70) ∧ a (.wire 52 31) = a (.wire 784 72) ∧ a (.virt 10392) = a (.wire 784 73) ∧ a (.wire 52 31) = a (.wire 784 74) ∧ a (.wire 52 31) = a (.wire 784 76) ∧ a (.virt 10393) = a (.wire 784 77) ∧ a (.wire 52 31) = a (.wire 784 78) ∧ a (.wire 52 31) = a (.wire 785 0) ∧ a (.virt 10394) = a (.wire 785 1) ∧ a (.wire 52 31) = a (.wire 785 2) ∧ a (.wire 52 31) = a (.wire 785 4) ∧ a (.virt 10395) = a (.wire 785 5) ∧ a (.wire 52 31) = a (.wire 785 6) ∧ a (.wire 52 31) = a (.wire 785 8) ∧ a (.virt 10396) = a (.wire 785 9) ∧ a (.wire 52 31) = a (.wire 785 10) ∧ a (.wire 52 31) = a (.wire 785 12) ∧ a (.virt 10397) = a (.wire 785 13) ∧ a (.wire 52 31) = a (.wire 785 14) ∧ a (.wire 52 31) = a (.wire 785 16) ∧ a (.virt 10398) = a (.wire 785 17) ∧ a (.wire 52 31) = a (.wire 785 18) ∧ a (.wire 52 31) = a (.wire 785 20) ∧ a (.virt 10399) = a (.wire 785 21) ∧ a (.wire 52 31) = a (.wire 785 22) ∧ a (.wire 52 31) = a (.wire 785 24) ∧ a (.virt 10400) = a (.wire 785 25) ∧ a (.wire 52 31) = a (.wire 785 26) ∧ a (.wire 52 31) = a (.wire 785 28) ∧ a (.virt 10401) = a (.wire 785 29) ∧ a (.wire 52 31) = a (.wire 785 30) ∧ a (.wire 52 67) = a (.wire 785 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1513, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1513, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1514 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 10570) = a (.wire 785 33) ∧ a (.wire 52 67) = a (.wire 785 34) ∧ a (.wire 52 67) = a (.wire 785 36) ∧ a (.virt 10571) = a (.wire 785 37) ∧ a (.wire 52 67) = a (.wire 785 38) ∧ a (.wire 52 67) = a (.wire 785 40) ∧ a (.virt 10572) = a (.wire 785 41) ∧ a (.wire 52 67) = a (.wire 785 42) ∧ a (.wire 52 67) = a (.wire 785 44) ∧ a (.virt 10573) = a (.wire 785 45) ∧ a (.wire 52 67) = a (.wire 785 46) ∧ a (.wire 52 67) = a (.wire 785 48) ∧ a (.virt 10574) = a (.wire 785 49) ∧ a (.wire 52 67) = a (.wire 785 50) ∧ a (.wire 52 67) = a (.wire 785 52) ∧ a (.virt 10575) = a (.wire 785 53) ∧ a (.wire 52 67) = a (.wire 785 54) ∧ a (.wire 52 67) = a (.wire 785 56) ∧ a (.virt 10576) = a (.wire 785 57) ∧ a (.wire 52 67) = a (.wire 785 58) ∧ a (.wire 52 67) = a (.wire 785 60) ∧ a (.virt 10577) = a (.wire 785 61) ∧ a (.wire 52 67) = a (.wire 785 62) ∧ a (.wire 52 67) = a (.wire 785 64) ∧ a (.virt 10578) = a (.wire 785 65) ∧ a (.wire 52 67) = a (.wire 785 66) ∧ a (.wire 52 67) = a (.wire 785 68) ∧ a (.virt 10579) = a (.wire 785 69) ∧ a (.wire 52 67) = a (.wire 785 70) ∧ a (.wire 52 67) = a (.wire 785 72) ∧ a (.virt 10580) = a (.wire 785 73) ∧ a (.wire 52 67) = a (.wire 785 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1514, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1514, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1515 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 52 67) = a (.wire 785 76) ∧ a (.virt 10581) = a (.wire 785 77) ∧ a (.wire 52 67) = a (.wire 785 78) ∧ a (.wire 52 67) = a (.wire 786 0) ∧ a (.virt 10582) = a (.wire 786 1) ∧ a (.wire 52 67) = a (.wire 786 2) ∧ a (.wire 52 67) = a (.wire 786 4) ∧ a (.virt 10583) = a (.wire 786 5) ∧ a (.wire 52 67) = a (.wire 786 6) ∧ a (.wire 52 67) = a (.wire 786 8) ∧ a (.virt 10584) = a (.wire 786 9) ∧ a (.wire 52 67) = a (.wire 786 10) ∧ a (.wire 52 67) = a (.wire 786 12) ∧ a (.virt 10585) = a (.wire 786 13) ∧ a (.wire 52 67) = a (.wire 786 14) ∧ a (.wire 52 67) = a (.wire 786 16) ∧ a (.virt 10586) = a (.wire 786 17) ∧ a (.wire 52 67) = a (.wire 786 18) ∧ a (.wire 52 67) = a (.wire 786 20) ∧ a (.virt 10587) = a (.wire 786 21) ∧ a (.wire 52 67) = a (.wire 786 22) ∧ a (.wire 52 67) = a (.wire 786 24) ∧ a (.virt 10588) = a (.wire 786 25) ∧ a (.wire 52 67) = a (.wire 786 26) ∧ a (.wire 52 67) = a (.wire 786 28) ∧ a (.virt 10589) = a (.wire 786 29) ∧ a (.wire 52 67) = a (.wire 786 30) ∧ a (.wire 52 67) = a (.wire 786 32) ∧ a (.virt 10590) = a (.wire 786 33) ∧ a (.wire 52 67) = a (.wire 786 34) ∧ a (.wire 52 67) = a (.wire 786 36) ∧ a (.virt 10591) = a (.wire 786 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1515, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1515, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1516 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 52 67) = a (.wire 786 38) ∧ a (.wire 52 67) = a (.wire 786 40) ∧ a (.virt 10592) = a (.wire 786 41) ∧ a (.wire 52 67) = a (.wire 786 42) ∧ a (.wire 52 67) = a (.wire 786 44) ∧ a (.virt 10593) = a (.wire 786 45) ∧ a (.wire 52 67) = a (.wire 786 46) ∧ a (.wire 52 67) = a (.wire 786 48) ∧ a (.virt 10594) = a (.wire 786 49) ∧ a (.wire 52 67) = a (.wire 786 50) ∧ a (.wire 52 67) = a (.wire 786 52) ∧ a (.virt 10595) = a (.wire 786 53) ∧ a (.wire 52 67) = a (.wire 786 54) ∧ a (.wire 52 67) = a (.wire 786 56) ∧ a (.virt 10596) = a (.wire 786 57) ∧ a (.wire 52 67) = a (.wire 786 58) ∧ a (.wire 52 67) = a (.wire 786 60) ∧ a (.virt 10597) = a (.wire 786 61) ∧ a (.wire 52 67) = a (.wire 786 62) ∧ a (.wire 52 67) = a (.wire 786 64) ∧ a (.virt 10598) = a (.wire 786 65) ∧ a (.wire 52 67) = a (.wire 786 66) ∧ a (.wire 52 67) = a (.wire 786 68) ∧ a (.virt 10599) = a (.wire 786 69) ∧ a (.wire 52 67) = a (.wire 786 70) ∧ a (.wire 52 67) = a (.wire 786 72) ∧ a (.virt 10600) = a (.wire 786 73) ∧ a (.wire 52 67) = a (.wire 786 74) ∧ a (.wire 52 67) = a (.wire 786 76) ∧ a (.virt 10601) = a (.wire 786 77) ∧ a (.wire 52 67) = a (.wire 786 78) ∧ a (.wire 55 23) = a (.wire 787 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1516, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1516, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1517 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 10770) = a (.wire 787 1) ∧ a (.wire 55 23) = a (.wire 787 2) ∧ a (.wire 55 23) = a (.wire 787 4) ∧ a (.virt 10771) = a (.wire 787 5) ∧ a (.wire 55 23) = a (.wire 787 6) ∧ a (.wire 55 23) = a (.wire 787 8) ∧ a (.virt 10772) = a (.wire 787 9) ∧ a (.wire 55 23) = a (.wire 787 10) ∧ a (.wire 55 23) = a (.wire 787 12) ∧ a (.virt 10773) = a (.wire 787 13) ∧ a (.wire 55 23) = a (.wire 787 14) ∧ a (.wire 55 23) = a (.wire 787 16) ∧ a (.virt 10774) = a (.wire 787 17) ∧ a (.wire 55 23) = a (.wire 787 18) ∧ a (.wire 55 23) = a (.wire 787 20) ∧ a (.virt 10775) = a (.wire 787 21) ∧ a (.wire 55 23) = a (.wire 787 22) ∧ a (.wire 55 23) = a (.wire 787 24) ∧ a (.virt 10776) = a (.wire 787 25) ∧ a (.wire 55 23) = a (.wire 787 26) ∧ a (.wire 55 23) = a (.wire 787 28) ∧ a (.virt 10777) = a (.wire 787 29) ∧ a (.wire 55 23) = a (.wire 787 30) ∧ a (.wire 55 23) = a (.wire 787 32) ∧ a (.virt 10778) = a (.wire 787 33) ∧ a (.wire 55 23) = a (.wire 787 34) ∧ a (.wire 55 23) = a (.wire 787 36) ∧ a (.virt 10779) = a (.wire 787 37) ∧ a (.wire 55 23) = a (.wire 787 38) ∧ a (.wire 55 23) = a (.wire 787 40) ∧ a (.virt 10780) = a (.wire 787 41) ∧ a (.wire 55 23) = a (.wire 787 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1517, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1517, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1518 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 55 23) = a (.wire 787 44) ∧ a (.virt 10781) = a (.wire 787 45) ∧ a (.wire 55 23) = a (.wire 787 46) ∧ a (.wire 55 23) = a (.wire 787 48) ∧ a (.virt 10782) = a (.wire 787 49) ∧ a (.wire 55 23) = a (.wire 787 50) ∧ a (.wire 55 23) = a (.wire 787 52) ∧ a (.virt 10783) = a (.wire 787 53) ∧ a (.wire 55 23) = a (.wire 787 54) ∧ a (.wire 55 23) = a (.wire 787 56) ∧ a (.virt 10784) = a (.wire 787 57) ∧ a (.wire 55 23) = a (.wire 787 58) ∧ a (.wire 55 23) = a (.wire 787 60) ∧ a (.virt 10785) = a (.wire 787 61) ∧ a (.wire 55 23) = a (.wire 787 62) ∧ a (.wire 55 23) = a (.wire 787 64) ∧ a (.virt 10786) = a (.wire 787 65) ∧ a (.wire 55 23) = a (.wire 787 66) ∧ a (.wire 55 23) = a (.wire 787 68) ∧ a (.virt 10787) = a (.wire 787 69) ∧ a (.wire 55 23) = a (.wire 787 70) ∧ a (.wire 55 23) = a (.wire 787 72) ∧ a (.virt 10788) = a (.wire 787 73) ∧ a (.wire 55 23) = a (.wire 787 74) ∧ a (.wire 55 23) = a (.wire 787 76) ∧ a (.virt 10789) = a (.wire 787 77) ∧ a (.wire 55 23) = a (.wire 787 78) ∧ a (.wire 55 23) = a (.wire 788 0) ∧ a (.virt 10790) = a (.wire 788 1) ∧ a (.wire 55 23) = a (.wire 788 2) ∧ a (.wire 55 23) = a (.wire 788 4) ∧ a (.virt 10791) = a (.wire 788 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1518, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1518, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1519 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 55 23) = a (.wire 788 6) ∧ a (.wire 55 23) = a (.wire 788 8) ∧ a (.virt 10792) = a (.wire 788 9) ∧ a (.wire 55 23) = a (.wire 788 10) ∧ a (.wire 55 23) = a (.wire 788 12) ∧ a (.virt 10793) = a (.wire 788 13) ∧ a (.wire 55 23) = a (.wire 788 14) ∧ a (.wire 55 23) = a (.wire 788 16) ∧ a (.virt 10794) = a (.wire 788 17) ∧ a (.wire 55 23) = a (.wire 788 18) ∧ a (.wire 55 23) = a (.wire 788 20) ∧ a (.virt 10795) = a (.wire 788 21) ∧ a (.wire 55 23) = a (.wire 788 22) ∧ a (.wire 55 23) = a (.wire 788 24) ∧ a (.virt 10796) = a (.wire 788 25) ∧ a (.wire 55 23) = a (.wire 788 26) ∧ a (.wire 55 23) = a (.wire 788 28) ∧ a (.virt 10797) = a (.wire 788 29) ∧ a (.wire 55 23) = a (.wire 788 30) ∧ a (.wire 55 23) = a (.wire 788 32) ∧ a (.virt 10798) = a (.wire 788 33) ∧ a (.wire 55 23) = a (.wire 788 34) ∧ a (.wire 55 23) = a (.wire 788 36) ∧ a (.virt 10799) = a (.wire 788 37) ∧ a (.wire 55 23) = a (.wire 788 38) ∧ a (.wire 55 23) = a (.wire 788 40) ∧ a (.virt 10800) = a (.wire 788 41) ∧ a (.wire 55 23) = a (.wire 788 42) ∧ a (.wire 55 23) = a (.wire 788 44) ∧ a (.virt 10801) = a (.wire 788 45) ∧ a (.wire 55 23) = a (.wire 788 46) ∧ a (.wire 55 59) = a (.wire 788 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1519, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1519, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1520 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 10970) = a (.wire 788 49) ∧ a (.wire 55 59) = a (.wire 788 50) ∧ a (.wire 55 59) = a (.wire 788 52) ∧ a (.virt 10971) = a (.wire 788 53) ∧ a (.wire 55 59) = a (.wire 788 54) ∧ a (.wire 55 59) = a (.wire 788 56) ∧ a (.virt 10972) = a (.wire 788 57) ∧ a (.wire 55 59) = a (.wire 788 58) ∧ a (.wire 55 59) = a (.wire 788 60) ∧ a (.virt 10973) = a (.wire 788 61) ∧ a (.wire 55 59) = a (.wire 788 62) ∧ a (.wire 55 59) = a (.wire 788 64) ∧ a (.virt 10974) = a (.wire 788 65) ∧ a (.wire 55 59) = a (.wire 788 66) ∧ a (.wire 55 59) = a (.wire 788 68) ∧ a (.virt 10975) = a (.wire 788 69) ∧ a (.wire 55 59) = a (.wire 788 70) ∧ a (.wire 55 59) = a (.wire 788 72) ∧ a (.virt 10976) = a (.wire 788 73) ∧ a (.wire 55 59) = a (.wire 788 74) ∧ a (.wire 55 59) = a (.wire 788 76) ∧ a (.virt 10977) = a (.wire 788 77) ∧ a (.wire 55 59) = a (.wire 788 78) ∧ a (.wire 55 59) = a (.wire 789 0) ∧ a (.virt 10978) = a (.wire 789 1) ∧ a (.wire 55 59) = a (.wire 789 2) ∧ a (.wire 55 59) = a (.wire 789 4) ∧ a (.virt 10979) = a (.wire 789 5) ∧ a (.wire 55 59) = a (.wire 789 6) ∧ a (.wire 55 59) = a (.wire 789 8) ∧ a (.virt 10980) = a (.wire 789 9) ∧ a (.wire 55 59) = a (.wire 789 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1520, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1520, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1521 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 55 59) = a (.wire 789 12) ∧ a (.virt 10981) = a (.wire 789 13) ∧ a (.wire 55 59) = a (.wire 789 14) ∧ a (.wire 55 59) = a (.wire 789 16) ∧ a (.virt 10982) = a (.wire 789 17) ∧ a (.wire 55 59) = a (.wire 789 18) ∧ a (.wire 55 59) = a (.wire 789 20) ∧ a (.virt 10983) = a (.wire 789 21) ∧ a (.wire 55 59) = a (.wire 789 22) ∧ a (.wire 55 59) = a (.wire 789 24) ∧ a (.virt 10984) = a (.wire 789 25) ∧ a (.wire 55 59) = a (.wire 789 26) ∧ a (.wire 55 59) = a (.wire 789 28) ∧ a (.virt 10985) = a (.wire 789 29) ∧ a (.wire 55 59) = a (.wire 789 30) ∧ a (.wire 55 59) = a (.wire 789 32) ∧ a (.virt 10986) = a (.wire 789 33) ∧ a (.wire 55 59) = a (.wire 789 34) ∧ a (.wire 55 59) = a (.wire 789 36) ∧ a (.virt 10987) = a (.wire 789 37) ∧ a (.wire 55 59) = a (.wire 789 38) ∧ a (.wire 55 59) = a (.wire 789 40) ∧ a (.virt 10988) = a (.wire 789 41) ∧ a (.wire 55 59) = a (.wire 789 42) ∧ a (.wire 55 59) = a (.wire 789 44) ∧ a (.virt 10989) = a (.wire 789 45) ∧ a (.wire 55 59) = a (.wire 789 46) ∧ a (.wire 55 59) = a (.wire 789 48) ∧ a (.virt 10990) = a (.wire 789 49) ∧ a (.wire 55 59) = a (.wire 789 50) ∧ a (.wire 55 59) = a (.wire 789 52) ∧ a (.virt 10991) = a (.wire 789 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1521, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1521, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1522 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 55 59) = a (.wire 789 54) ∧ a (.wire 55 59) = a (.wire 789 56) ∧ a (.virt 10992) = a (.wire 789 57) ∧ a (.wire 55 59) = a (.wire 789 58) ∧ a (.wire 55 59) = a (.wire 789 60) ∧ a (.virt 10993) = a (.wire 789 61) ∧ a (.wire 55 59) = a (.wire 789 62) ∧ a (.wire 55 59) = a (.wire 789 64) ∧ a (.virt 10994) = a (.wire 789 65) ∧ a (.wire 55 59) = a (.wire 789 66) ∧ a (.wire 55 59) = a (.wire 789 68) ∧ a (.virt 10995) = a (.wire 789 69) ∧ a (.wire 55 59) = a (.wire 789 70) ∧ a (.wire 55 59) = a (.wire 789 72) ∧ a (.virt 10996) = a (.wire 789 73) ∧ a (.wire 55 59) = a (.wire 789 74) ∧ a (.wire 55 59) = a (.wire 789 76) ∧ a (.virt 10997) = a (.wire 789 77) ∧ a (.wire 55 59) = a (.wire 789 78) ∧ a (.wire 55 59) = a (.wire 790 0) ∧ a (.virt 10998) = a (.wire 790 1) ∧ a (.wire 55 59) = a (.wire 790 2) ∧ a (.wire 55 59) = a (.wire 790 4) ∧ a (.virt 10999) = a (.wire 790 5) ∧ a (.wire 55 59) = a (.wire 790 6) ∧ a (.wire 55 59) = a (.wire 790 8) ∧ a (.virt 11000) = a (.wire 790 9) ∧ a (.wire 55 59) = a (.wire 790 10) ∧ a (.wire 55 59) = a (.wire 790 12) ∧ a (.virt 11001) = a (.wire 790 13) ∧ a (.wire 55 59) = a (.wire 790 14) ∧ a (.wire 57 15) = a (.wire 790 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1522, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1522, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1523 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 11170) = a (.wire 790 17) ∧ a (.wire 57 15) = a (.wire 790 18) ∧ a (.wire 57 15) = a (.wire 790 20) ∧ a (.virt 11171) = a (.wire 790 21) ∧ a (.wire 57 15) = a (.wire 790 22) ∧ a (.wire 57 15) = a (.wire 790 24) ∧ a (.virt 11172) = a (.wire 790 25) ∧ a (.wire 57 15) = a (.wire 790 26) ∧ a (.wire 57 15) = a (.wire 790 28) ∧ a (.virt 11173) = a (.wire 790 29) ∧ a (.wire 57 15) = a (.wire 790 30) ∧ a (.wire 57 15) = a (.wire 790 32) ∧ a (.virt 11174) = a (.wire 790 33) ∧ a (.wire 57 15) = a (.wire 790 34) ∧ a (.wire 57 15) = a (.wire 790 36) ∧ a (.virt 11175) = a (.wire 790 37) ∧ a (.wire 57 15) = a (.wire 790 38) ∧ a (.wire 57 15) = a (.wire 790 40) ∧ a (.virt 11176) = a (.wire 790 41) ∧ a (.wire 57 15) = a (.wire 790 42) ∧ a (.wire 57 15) = a (.wire 790 44) ∧ a (.virt 11177) = a (.wire 790 45) ∧ a (.wire 57 15) = a (.wire 790 46) ∧ a (.wire 57 15) = a (.wire 790 48) ∧ a (.virt 11178) = a (.wire 790 49) ∧ a (.wire 57 15) = a (.wire 790 50) ∧ a (.wire 57 15) = a (.wire 790 52) ∧ a (.virt 11179) = a (.wire 790 53) ∧ a (.wire 57 15) = a (.wire 790 54) ∧ a (.wire 57 15) = a (.wire 790 56) ∧ a (.virt 11180) = a (.wire 790 57) ∧ a (.wire 57 15) = a (.wire 790 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1523, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1523, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1524 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 57 15) = a (.wire 790 60) ∧ a (.virt 11181) = a (.wire 790 61) ∧ a (.wire 57 15) = a (.wire 790 62) ∧ a (.wire 57 15) = a (.wire 790 64) ∧ a (.virt 11182) = a (.wire 790 65) ∧ a (.wire 57 15) = a (.wire 790 66) ∧ a (.wire 57 15) = a (.wire 790 68) ∧ a (.virt 11183) = a (.wire 790 69) ∧ a (.wire 57 15) = a (.wire 790 70) ∧ a (.wire 57 15) = a (.wire 790 72) ∧ a (.virt 11184) = a (.wire 790 73) ∧ a (.wire 57 15) = a (.wire 790 74) ∧ a (.wire 57 15) = a (.wire 790 76) ∧ a (.virt 11185) = a (.wire 790 77) ∧ a (.wire 57 15) = a (.wire 790 78) ∧ a (.wire 57 15) = a (.wire 791 0) ∧ a (.virt 11186) = a (.wire 791 1) ∧ a (.wire 57 15) = a (.wire 791 2) ∧ a (.wire 57 15) = a (.wire 791 4) ∧ a (.virt 11187) = a (.wire 791 5) ∧ a (.wire 57 15) = a (.wire 791 6) ∧ a (.wire 57 15) = a (.wire 791 8) ∧ a (.virt 11188) = a (.wire 791 9) ∧ a (.wire 57 15) = a (.wire 791 10) ∧ a (.wire 57 15) = a (.wire 791 12) ∧ a (.virt 11189) = a (.wire 791 13) ∧ a (.wire 57 15) = a (.wire 791 14) ∧ a (.wire 57 15) = a (.wire 791 16) ∧ a (.virt 11190) = a (.wire 791 17) ∧ a (.wire 57 15) = a (.wire 791 18) ∧ a (.wire 57 15) = a (.wire 791 20) ∧ a (.virt 11191) = a (.wire 791 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1524, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1524, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1525 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 57 15) = a (.wire 791 22) ∧ a (.wire 57 15) = a (.wire 791 24) ∧ a (.virt 11192) = a (.wire 791 25) ∧ a (.wire 57 15) = a (.wire 791 26) ∧ a (.wire 57 15) = a (.wire 791 28) ∧ a (.virt 11193) = a (.wire 791 29) ∧ a (.wire 57 15) = a (.wire 791 30) ∧ a (.wire 57 15) = a (.wire 791 32) ∧ a (.virt 11194) = a (.wire 791 33) ∧ a (.wire 57 15) = a (.wire 791 34) ∧ a (.wire 57 15) = a (.wire 791 36) ∧ a (.virt 11195) = a (.wire 791 37) ∧ a (.wire 57 15) = a (.wire 791 38) ∧ a (.wire 57 15) = a (.wire 791 40) ∧ a (.virt 11196) = a (.wire 791 41) ∧ a (.wire 57 15) = a (.wire 791 42) ∧ a (.wire 57 15) = a (.wire 791 44) ∧ a (.virt 11197) = a (.wire 791 45) ∧ a (.wire 57 15) = a (.wire 791 46) ∧ a (.wire 57 15) = a (.wire 791 48) ∧ a (.virt 11198) = a (.wire 791 49) ∧ a (.wire 57 15) = a (.wire 791 50) ∧ a (.wire 57 15) = a (.wire 791 52) ∧ a (.virt 11199) = a (.wire 791 53) ∧ a (.wire 57 15) = a (.wire 791 54) ∧ a (.wire 57 15) = a (.wire 791 56) ∧ a (.virt 11200) = a (.wire 791 57) ∧ a (.wire 57 15) = a (.wire 791 58) ∧ a (.wire 57 15) = a (.wire 791 60) ∧ a (.virt 11201) = a (.wire 791 61) ∧ a (.wire 57 15) = a (.wire 791 62) ∧ a (.wire 57 51) = a (.wire 791 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1525, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1525, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1526 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 11370) = a (.wire 791 65) ∧ a (.wire 57 51) = a (.wire 791 66) ∧ a (.wire 57 51) = a (.wire 791 68) ∧ a (.virt 11371) = a (.wire 791 69) ∧ a (.wire 57 51) = a (.wire 791 70) ∧ a (.wire 57 51) = a (.wire 791 72) ∧ a (.virt 11372) = a (.wire 791 73) ∧ a (.wire 57 51) = a (.wire 791 74) ∧ a (.wire 57 51) = a (.wire 791 76) ∧ a (.virt 11373) = a (.wire 791 77) ∧ a (.wire 57 51) = a (.wire 791 78) ∧ a (.wire 57 51) = a (.wire 792 0) ∧ a (.virt 11374) = a (.wire 792 1) ∧ a (.wire 57 51) = a (.wire 792 2) ∧ a (.wire 57 51) = a (.wire 792 4) ∧ a (.virt 11375) = a (.wire 792 5) ∧ a (.wire 57 51) = a (.wire 792 6) ∧ a (.wire 57 51) = a (.wire 792 8) ∧ a (.virt 11376) = a (.wire 792 9) ∧ a (.wire 57 51) = a (.wire 792 10) ∧ a (.wire 57 51) = a (.wire 792 12) ∧ a (.virt 11377) = a (.wire 792 13) ∧ a (.wire 57 51) = a (.wire 792 14) ∧ a (.wire 57 51) = a (.wire 792 16) ∧ a (.virt 11378) = a (.wire 792 17) ∧ a (.wire 57 51) = a (.wire 792 18) ∧ a (.wire 57 51) = a (.wire 792 20) ∧ a (.virt 11379) = a (.wire 792 21) ∧ a (.wire 57 51) = a (.wire 792 22) ∧ a (.wire 57 51) = a (.wire 792 24) ∧ a (.virt 11380) = a (.wire 792 25) ∧ a (.wire 57 51) = a (.wire 792 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1526, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1526, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1527 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 57 51) = a (.wire 792 28) ∧ a (.virt 11381) = a (.wire 792 29) ∧ a (.wire 57 51) = a (.wire 792 30) ∧ a (.wire 57 51) = a (.wire 792 32) ∧ a (.virt 11382) = a (.wire 792 33) ∧ a (.wire 57 51) = a (.wire 792 34) ∧ a (.wire 57 51) = a (.wire 792 36) ∧ a (.virt 11383) = a (.wire 792 37) ∧ a (.wire 57 51) = a (.wire 792 38) ∧ a (.wire 57 51) = a (.wire 792 40) ∧ a (.virt 11384) = a (.wire 792 41) ∧ a (.wire 57 51) = a (.wire 792 42) ∧ a (.wire 57 51) = a (.wire 792 44) ∧ a (.virt 11385) = a (.wire 792 45) ∧ a (.wire 57 51) = a (.wire 792 46) ∧ a (.wire 57 51) = a (.wire 792 48) ∧ a (.virt 11386) = a (.wire 792 49) ∧ a (.wire 57 51) = a (.wire 792 50) ∧ a (.wire 57 51) = a (.wire 792 52) ∧ a (.virt 11387) = a (.wire 792 53) ∧ a (.wire 57 51) = a (.wire 792 54) ∧ a (.wire 57 51) = a (.wire 792 56) ∧ a (.virt 11388) = a (.wire 792 57) ∧ a (.wire 57 51) = a (.wire 792 58) ∧ a (.wire 57 51) = a (.wire 792 60) ∧ a (.virt 11389) = a (.wire 792 61) ∧ a (.wire 57 51) = a (.wire 792 62) ∧ a (.wire 57 51) = a (.wire 792 64) ∧ a (.virt 11390) = a (.wire 792 65) ∧ a (.wire 57 51) = a (.wire 792 66) ∧ a (.wire 57 51) = a (.wire 792 68) ∧ a (.virt 11391) = a (.wire 792 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1527, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1527, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1528 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 57 51) = a (.wire 792 70) ∧ a (.wire 57 51) = a (.wire 792 72) ∧ a (.virt 11392) = a (.wire 792 73) ∧ a (.wire 57 51) = a (.wire 792 74) ∧ a (.wire 57 51) = a (.wire 792 76) ∧ a (.virt 11393) = a (.wire 792 77) ∧ a (.wire 57 51) = a (.wire 792 78) ∧ a (.wire 57 51) = a (.wire 793 0) ∧ a (.virt 11394) = a (.wire 793 1) ∧ a (.wire 57 51) = a (.wire 793 2) ∧ a (.wire 57 51) = a (.wire 793 4) ∧ a (.virt 11395) = a (.wire 793 5) ∧ a (.wire 57 51) = a (.wire 793 6) ∧ a (.wire 57 51) = a (.wire 793 8) ∧ a (.virt 11396) = a (.wire 793 9) ∧ a (.wire 57 51) = a (.wire 793 10) ∧ a (.wire 57 51) = a (.wire 793 12) ∧ a (.virt 11397) = a (.wire 793 13) ∧ a (.wire 57 51) = a (.wire 793 14) ∧ a (.wire 57 51) = a (.wire 793 16) ∧ a (.virt 11398) = a (.wire 793 17) ∧ a (.wire 57 51) = a (.wire 793 18) ∧ a (.wire 57 51) = a (.wire 793 20) ∧ a (.virt 11399) = a (.wire 793 21) ∧ a (.wire 57 51) = a (.wire 793 22) ∧ a (.wire 57 51) = a (.wire 793 24) ∧ a (.virt 11400) = a (.wire 793 25) ∧ a (.wire 57 51) = a (.wire 793 26) ∧ a (.wire 57 51) = a (.wire 793 28) ∧ a (.virt 11401) = a (.wire 793 29) ∧ a (.wire 57 51) = a (.wire 793 30) ∧ a (.wire 59 7) = a (.wire 793 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1528, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1528, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1529 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 11570) = a (.wire 793 33) ∧ a (.wire 59 7) = a (.wire 793 34) ∧ a (.wire 59 7) = a (.wire 793 36) ∧ a (.virt 11571) = a (.wire 793 37) ∧ a (.wire 59 7) = a (.wire 793 38) ∧ a (.wire 59 7) = a (.wire 793 40) ∧ a (.virt 11572) = a (.wire 793 41) ∧ a (.wire 59 7) = a (.wire 793 42) ∧ a (.wire 59 7) = a (.wire 793 44) ∧ a (.virt 11573) = a (.wire 793 45) ∧ a (.wire 59 7) = a (.wire 793 46) ∧ a (.wire 59 7) = a (.wire 793 48) ∧ a (.virt 11574) = a (.wire 793 49) ∧ a (.wire 59 7) = a (.wire 793 50) ∧ a (.wire 59 7) = a (.wire 793 52) ∧ a (.virt 11575) = a (.wire 793 53) ∧ a (.wire 59 7) = a (.wire 793 54) ∧ a (.wire 59 7) = a (.wire 793 56) ∧ a (.virt 11576) = a (.wire 793 57) ∧ a (.wire 59 7) = a (.wire 793 58) ∧ a (.wire 59 7) = a (.wire 793 60) ∧ a (.virt 11577) = a (.wire 793 61) ∧ a (.wire 59 7) = a (.wire 793 62) ∧ a (.wire 59 7) = a (.wire 793 64) ∧ a (.virt 11578) = a (.wire 793 65) ∧ a (.wire 59 7) = a (.wire 793 66) ∧ a (.wire 59 7) = a (.wire 793 68) ∧ a (.virt 11579) = a (.wire 793 69) ∧ a (.wire 59 7) = a (.wire 793 70) ∧ a (.wire 59 7) = a (.wire 793 72) ∧ a (.virt 11580) = a (.wire 793 73) ∧ a (.wire 59 7) = a (.wire 793 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1529, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1529, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1530 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 59 7) = a (.wire 793 76) ∧ a (.virt 11581) = a (.wire 793 77) ∧ a (.wire 59 7) = a (.wire 793 78) ∧ a (.wire 59 7) = a (.wire 794 0) ∧ a (.virt 11582) = a (.wire 794 1) ∧ a (.wire 59 7) = a (.wire 794 2) ∧ a (.wire 59 7) = a (.wire 794 4) ∧ a (.virt 11583) = a (.wire 794 5) ∧ a (.wire 59 7) = a (.wire 794 6) ∧ a (.wire 59 7) = a (.wire 794 8) ∧ a (.virt 11584) = a (.wire 794 9) ∧ a (.wire 59 7) = a (.wire 794 10) ∧ a (.wire 59 7) = a (.wire 794 12) ∧ a (.virt 11585) = a (.wire 794 13) ∧ a (.wire 59 7) = a (.wire 794 14) ∧ a (.wire 59 7) = a (.wire 794 16) ∧ a (.virt 11586) = a (.wire 794 17) ∧ a (.wire 59 7) = a (.wire 794 18) ∧ a (.wire 59 7) = a (.wire 794 20) ∧ a (.virt 11587) = a (.wire 794 21) ∧ a (.wire 59 7) = a (.wire 794 22) ∧ a (.wire 59 7) = a (.wire 794 24) ∧ a (.virt 11588) = a (.wire 794 25) ∧ a (.wire 59 7) = a (.wire 794 26) ∧ a (.wire 59 7) = a (.wire 794 28) ∧ a (.virt 11589) = a (.wire 794 29) ∧ a (.wire 59 7) = a (.wire 794 30) ∧ a (.wire 59 7) = a (.wire 794 32) ∧ a (.virt 11590) = a (.wire 794 33) ∧ a (.wire 59 7) = a (.wire 794 34) ∧ a (.wire 59 7) = a (.wire 794 36) ∧ a (.virt 11591) = a (.wire 794 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1530, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1530, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1531 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 59 7) = a (.wire 794 38) ∧ a (.wire 59 7) = a (.wire 794 40) ∧ a (.virt 11592) = a (.wire 794 41) ∧ a (.wire 59 7) = a (.wire 794 42) ∧ a (.wire 59 7) = a (.wire 794 44) ∧ a (.virt 11593) = a (.wire 794 45) ∧ a (.wire 59 7) = a (.wire 794 46) ∧ a (.wire 59 7) = a (.wire 794 48) ∧ a (.virt 11594) = a (.wire 794 49) ∧ a (.wire 59 7) = a (.wire 794 50) ∧ a (.wire 59 7) = a (.wire 794 52) ∧ a (.virt 11595) = a (.wire 794 53) ∧ a (.wire 59 7) = a (.wire 794 54) ∧ a (.wire 59 7) = a (.wire 794 56) ∧ a (.virt 11596) = a (.wire 794 57) ∧ a (.wire 59 7) = a (.wire 794 58) ∧ a (.wire 59 7) = a (.wire 794 60) ∧ a (.virt 11597) = a (.wire 794 61) ∧ a (.wire 59 7) = a (.wire 794 62) ∧ a (.wire 59 7) = a (.wire 794 64) ∧ a (.virt 11598) = a (.wire 794 65) ∧ a (.wire 59 7) = a (.wire 794 66) ∧ a (.wire 59 7) = a (.wire 794 68) ∧ a (.virt 11599) = a (.wire 794 69) ∧ a (.wire 59 7) = a (.wire 794 70) ∧ a (.wire 59 7) = a (.wire 794 72) ∧ a (.virt 11600) = a (.wire 794 73) ∧ a (.wire 59 7) = a (.wire 794 74) ∧ a (.wire 59 7) = a (.wire 794 76) ∧ a (.virt 11601) = a (.wire 794 77) ∧ a (.wire 59 7) = a (.wire 794 78) ∧ a (.wire 59 43) = a (.wire 795 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1531, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1531, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1532 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 11770) = a (.wire 795 1) ∧ a (.wire 59 43) = a (.wire 795 2) ∧ a (.wire 59 43) = a (.wire 795 4) ∧ a (.virt 11771) = a (.wire 795 5) ∧ a (.wire 59 43) = a (.wire 795 6) ∧ a (.wire 59 43) = a (.wire 795 8) ∧ a (.virt 11772) = a (.wire 795 9) ∧ a (.wire 59 43) = a (.wire 795 10) ∧ a (.wire 59 43) = a (.wire 795 12) ∧ a (.virt 11773) = a (.wire 795 13) ∧ a (.wire 59 43) = a (.wire 795 14) ∧ a (.wire 59 43) = a (.wire 795 16) ∧ a (.virt 11774) = a (.wire 795 17) ∧ a (.wire 59 43) = a (.wire 795 18) ∧ a (.wire 59 43) = a (.wire 795 20) ∧ a (.virt 11775) = a (.wire 795 21) ∧ a (.wire 59 43) = a (.wire 795 22) ∧ a (.wire 59 43) = a (.wire 795 24) ∧ a (.virt 11776) = a (.wire 795 25) ∧ a (.wire 59 43) = a (.wire 795 26) ∧ a (.wire 59 43) = a (.wire 795 28) ∧ a (.virt 11777) = a (.wire 795 29) ∧ a (.wire 59 43) = a (.wire 795 30) ∧ a (.wire 59 43) = a (.wire 795 32) ∧ a (.virt 11778) = a (.wire 795 33) ∧ a (.wire 59 43) = a (.wire 795 34) ∧ a (.wire 59 43) = a (.wire 795 36) ∧ a (.virt 11779) = a (.wire 795 37) ∧ a (.wire 59 43) = a (.wire 795 38) ∧ a (.wire 59 43) = a (.wire 795 40) ∧ a (.virt 11780) = a (.wire 795 41) ∧ a (.wire 59 43) = a (.wire 795 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1532, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1532, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1533 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 59 43) = a (.wire 795 44) ∧ a (.virt 11781) = a (.wire 795 45) ∧ a (.wire 59 43) = a (.wire 795 46) ∧ a (.wire 59 43) = a (.wire 795 48) ∧ a (.virt 11782) = a (.wire 795 49) ∧ a (.wire 59 43) = a (.wire 795 50) ∧ a (.wire 59 43) = a (.wire 795 52) ∧ a (.virt 11783) = a (.wire 795 53) ∧ a (.wire 59 43) = a (.wire 795 54) ∧ a (.wire 59 43) = a (.wire 795 56) ∧ a (.virt 11784) = a (.wire 795 57) ∧ a (.wire 59 43) = a (.wire 795 58) ∧ a (.wire 59 43) = a (.wire 795 60) ∧ a (.virt 11785) = a (.wire 795 61) ∧ a (.wire 59 43) = a (.wire 795 62) ∧ a (.wire 59 43) = a (.wire 795 64) ∧ a (.virt 11786) = a (.wire 795 65) ∧ a (.wire 59 43) = a (.wire 795 66) ∧ a (.wire 59 43) = a (.wire 795 68) ∧ a (.virt 11787) = a (.wire 795 69) ∧ a (.wire 59 43) = a (.wire 795 70) ∧ a (.wire 59 43) = a (.wire 795 72) ∧ a (.virt 11788) = a (.wire 795 73) ∧ a (.wire 59 43) = a (.wire 795 74) ∧ a (.wire 59 43) = a (.wire 795 76) ∧ a (.virt 11789) = a (.wire 795 77) ∧ a (.wire 59 43) = a (.wire 795 78) ∧ a (.wire 59 43) = a (.wire 796 0) ∧ a (.virt 11790) = a (.wire 796 1) ∧ a (.wire 59 43) = a (.wire 796 2) ∧ a (.wire 59 43) = a (.wire 796 4) ∧ a (.virt 11791) = a (.wire 796 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1533, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1533, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1534 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 59 43) = a (.wire 796 6) ∧ a (.wire 59 43) = a (.wire 796 8) ∧ a (.virt 11792) = a (.wire 796 9) ∧ a (.wire 59 43) = a (.wire 796 10) ∧ a (.wire 59 43) = a (.wire 796 12) ∧ a (.virt 11793) = a (.wire 796 13) ∧ a (.wire 59 43) = a (.wire 796 14) ∧ a (.wire 59 43) = a (.wire 796 16) ∧ a (.virt 11794) = a (.wire 796 17) ∧ a (.wire 59 43) = a (.wire 796 18) ∧ a (.wire 59 43) = a (.wire 796 20) ∧ a (.virt 11795) = a (.wire 796 21) ∧ a (.wire 59 43) = a (.wire 796 22) ∧ a (.wire 59 43) = a (.wire 796 24) ∧ a (.virt 11796) = a (.wire 796 25) ∧ a (.wire 59 43) = a (.wire 796 26) ∧ a (.wire 59 43) = a (.wire 796 28) ∧ a (.virt 11797) = a (.wire 796 29) ∧ a (.wire 59 43) = a (.wire 796 30) ∧ a (.wire 59 43) = a (.wire 796 32) ∧ a (.virt 11798) = a (.wire 796 33) ∧ a (.wire 59 43) = a (.wire 796 34) ∧ a (.wire 59 43) = a (.wire 796 36) ∧ a (.virt 11799) = a (.wire 796 37) ∧ a (.wire 59 43) = a (.wire 796 38) ∧ a (.wire 59 43) = a (.wire 796 40) ∧ a (.virt 11800) = a (.wire 796 41) ∧ a (.wire 59 43) = a (.wire 796 42) ∧ a (.wire 59 43) = a (.wire 796 44) ∧ a (.virt 11801) = a (.wire 796 45) ∧ a (.wire 59 43) = a (.wire 796 46) ∧ a (.wire 59 79) = a (.wire 796 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1534, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1534, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1535 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 11970) = a (.wire 796 49) ∧ a (.wire 59 79) = a (.wire 796 50) ∧ a (.wire 59 79) = a (.wire 796 52) ∧ a (.virt 11971) = a (.wire 796 53) ∧ a (.wire 59 79) = a (.wire 796 54) ∧ a (.wire 59 79) = a (.wire 796 56) ∧ a (.virt 11972) = a (.wire 796 57) ∧ a (.wire 59 79) = a (.wire 796 58) ∧ a (.wire 59 79) = a (.wire 796 60) ∧ a (.virt 11973) = a (.wire 796 61) ∧ a (.wire 59 79) = a (.wire 796 62) ∧ a (.wire 59 79) = a (.wire 796 64) ∧ a (.virt 11974) = a (.wire 796 65) ∧ a (.wire 59 79) = a (.wire 796 66) ∧ a (.wire 59 79) = a (.wire 796 68) ∧ a (.virt 11975) = a (.wire 796 69) ∧ a (.wire 59 79) = a (.wire 796 70) ∧ a (.wire 59 79) = a (.wire 796 72) ∧ a (.virt 11976) = a (.wire 796 73) ∧ a (.wire 59 79) = a (.wire 796 74) ∧ a (.wire 59 79) = a (.wire 796 76) ∧ a (.virt 11977) = a (.wire 796 77) ∧ a (.wire 59 79) = a (.wire 796 78) ∧ a (.wire 59 79) = a (.wire 797 0) ∧ a (.virt 11978) = a (.wire 797 1) ∧ a (.wire 59 79) = a (.wire 797 2) ∧ a (.wire 59 79) = a (.wire 797 4) ∧ a (.virt 11979) = a (.wire 797 5) ∧ a (.wire 59 79) = a (.wire 797 6) ∧ a (.wire 59 79) = a (.wire 797 8) ∧ a (.virt 11980) = a (.wire 797 9) ∧ a (.wire 59 79) = a (.wire 797 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1535, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1535, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1536 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 59 79) = a (.wire 797 12) ∧ a (.virt 11981) = a (.wire 797 13) ∧ a (.wire 59 79) = a (.wire 797 14) ∧ a (.wire 59 79) = a (.wire 797 16) ∧ a (.virt 11982) = a (.wire 797 17) ∧ a (.wire 59 79) = a (.wire 797 18) ∧ a (.wire 59 79) = a (.wire 797 20) ∧ a (.virt 11983) = a (.wire 797 21) ∧ a (.wire 59 79) = a (.wire 797 22) ∧ a (.wire 59 79) = a (.wire 797 24) ∧ a (.virt 11984) = a (.wire 797 25) ∧ a (.wire 59 79) = a (.wire 797 26) ∧ a (.wire 59 79) = a (.wire 797 28) ∧ a (.virt 11985) = a (.wire 797 29) ∧ a (.wire 59 79) = a (.wire 797 30) ∧ a (.wire 59 79) = a (.wire 797 32) ∧ a (.virt 11986) = a (.wire 797 33) ∧ a (.wire 59 79) = a (.wire 797 34) ∧ a (.wire 59 79) = a (.wire 797 36) ∧ a (.virt 11987) = a (.wire 797 37) ∧ a (.wire 59 79) = a (.wire 797 38) ∧ a (.wire 59 79) = a (.wire 797 40) ∧ a (.virt 11988) = a (.wire 797 41) ∧ a (.wire 59 79) = a (.wire 797 42) ∧ a (.wire 59 79) = a (.wire 797 44) ∧ a (.virt 11989) = a (.wire 797 45) ∧ a (.wire 59 79) = a (.wire 797 46) ∧ a (.wire 59 79) = a (.wire 797 48) ∧ a (.virt 11990) = a (.wire 797 49) ∧ a (.wire 59 79) = a (.wire 797 50) ∧ a (.wire 59 79) = a (.wire 797 52) ∧ a (.virt 11991) = a (.wire 797 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1536, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1536, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1537 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 59 79) = a (.wire 797 54) ∧ a (.wire 59 79) = a (.wire 797 56) ∧ a (.virt 11992) = a (.wire 797 57) ∧ a (.wire 59 79) = a (.wire 797 58) ∧ a (.wire 59 79) = a (.wire 797 60) ∧ a (.virt 11993) = a (.wire 797 61) ∧ a (.wire 59 79) = a (.wire 797 62) ∧ a (.wire 59 79) = a (.wire 797 64) ∧ a (.virt 11994) = a (.wire 797 65) ∧ a (.wire 59 79) = a (.wire 797 66) ∧ a (.wire 59 79) = a (.wire 797 68) ∧ a (.virt 11995) = a (.wire 797 69) ∧ a (.wire 59 79) = a (.wire 797 70) ∧ a (.wire 59 79) = a (.wire 797 72) ∧ a (.virt 11996) = a (.wire 797 73) ∧ a (.wire 59 79) = a (.wire 797 74) ∧ a (.wire 59 79) = a (.wire 797 76) ∧ a (.virt 11997) = a (.wire 797 77) ∧ a (.wire 59 79) = a (.wire 797 78) ∧ a (.wire 59 79) = a (.wire 798 0) ∧ a (.virt 11998) = a (.wire 798 1) ∧ a (.wire 59 79) = a (.wire 798 2) ∧ a (.wire 59 79) = a (.wire 798 4) ∧ a (.virt 11999) = a (.wire 798 5) ∧ a (.wire 59 79) = a (.wire 798 6) ∧ a (.wire 59 79) = a (.wire 798 8) ∧ a (.virt 12000) = a (.wire 798 9) ∧ a (.wire 59 79) = a (.wire 798 10) ∧ a (.wire 59 79) = a (.wire 798 12) ∧ a (.virt 12001) = a (.wire 798 13) ∧ a (.wire 59 79) = a (.wire 798 14) ∧ a (.wire 61 35) = a (.wire 798 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1537, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1537, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1538 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 12170) = a (.wire 798 17) ∧ a (.wire 61 35) = a (.wire 798 18) ∧ a (.wire 61 35) = a (.wire 798 20) ∧ a (.virt 12171) = a (.wire 798 21) ∧ a (.wire 61 35) = a (.wire 798 22) ∧ a (.wire 61 35) = a (.wire 798 24) ∧ a (.virt 12172) = a (.wire 798 25) ∧ a (.wire 61 35) = a (.wire 798 26) ∧ a (.wire 61 35) = a (.wire 798 28) ∧ a (.virt 12173) = a (.wire 798 29) ∧ a (.wire 61 35) = a (.wire 798 30) ∧ a (.wire 61 35) = a (.wire 798 32) ∧ a (.virt 12174) = a (.wire 798 33) ∧ a (.wire 61 35) = a (.wire 798 34) ∧ a (.wire 61 35) = a (.wire 798 36) ∧ a (.virt 12175) = a (.wire 798 37) ∧ a (.wire 61 35) = a (.wire 798 38) ∧ a (.wire 61 35) = a (.wire 798 40) ∧ a (.virt 12176) = a (.wire 798 41) ∧ a (.wire 61 35) = a (.wire 798 42) ∧ a (.wire 61 35) = a (.wire 798 44) ∧ a (.virt 12177) = a (.wire 798 45) ∧ a (.wire 61 35) = a (.wire 798 46) ∧ a (.wire 61 35) = a (.wire 798 48) ∧ a (.virt 12178) = a (.wire 798 49) ∧ a (.wire 61 35) = a (.wire 798 50) ∧ a (.wire 61 35) = a (.wire 798 52) ∧ a (.virt 12179) = a (.wire 798 53) ∧ a (.wire 61 35) = a (.wire 798 54) ∧ a (.wire 61 35) = a (.wire 798 56) ∧ a (.virt 12180) = a (.wire 798 57) ∧ a (.wire 61 35) = a (.wire 798 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1538, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1538, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1539 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 61 35) = a (.wire 798 60) ∧ a (.virt 12181) = a (.wire 798 61) ∧ a (.wire 61 35) = a (.wire 798 62) ∧ a (.wire 61 35) = a (.wire 798 64) ∧ a (.virt 12182) = a (.wire 798 65) ∧ a (.wire 61 35) = a (.wire 798 66) ∧ a (.wire 61 35) = a (.wire 798 68) ∧ a (.virt 12183) = a (.wire 798 69) ∧ a (.wire 61 35) = a (.wire 798 70) ∧ a (.wire 61 35) = a (.wire 798 72) ∧ a (.virt 12184) = a (.wire 798 73) ∧ a (.wire 61 35) = a (.wire 798 74) ∧ a (.wire 61 35) = a (.wire 798 76) ∧ a (.virt 12185) = a (.wire 798 77) ∧ a (.wire 61 35) = a (.wire 798 78) ∧ a (.wire 61 35) = a (.wire 799 0) ∧ a (.virt 12186) = a (.wire 799 1) ∧ a (.wire 61 35) = a (.wire 799 2) ∧ a (.wire 61 35) = a (.wire 799 4) ∧ a (.virt 12187) = a (.wire 799 5) ∧ a (.wire 61 35) = a (.wire 799 6) ∧ a (.wire 61 35) = a (.wire 799 8) ∧ a (.virt 12188) = a (.wire 799 9) ∧ a (.wire 61 35) = a (.wire 799 10) ∧ a (.wire 61 35) = a (.wire 799 12) ∧ a (.virt 12189) = a (.wire 799 13) ∧ a (.wire 61 35) = a (.wire 799 14) ∧ a (.wire 61 35) = a (.wire 799 16) ∧ a (.virt 12190) = a (.wire 799 17) ∧ a (.wire 61 35) = a (.wire 799 18) ∧ a (.wire 61 35) = a (.wire 799 20) ∧ a (.virt 12191) = a (.wire 799 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1539, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1539, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1540 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 61 35) = a (.wire 799 22) ∧ a (.wire 61 35) = a (.wire 799 24) ∧ a (.virt 12192) = a (.wire 799 25) ∧ a (.wire 61 35) = a (.wire 799 26) ∧ a (.wire 61 35) = a (.wire 799 28) ∧ a (.virt 12193) = a (.wire 799 29) ∧ a (.wire 61 35) = a (.wire 799 30) ∧ a (.wire 61 35) = a (.wire 799 32) ∧ a (.virt 12194) = a (.wire 799 33) ∧ a (.wire 61 35) = a (.wire 799 34) ∧ a (.wire 61 35) = a (.wire 799 36) ∧ a (.virt 12195) = a (.wire 799 37) ∧ a (.wire 61 35) = a (.wire 799 38) ∧ a (.wire 61 35) = a (.wire 799 40) ∧ a (.virt 12196) = a (.wire 799 41) ∧ a (.wire 61 35) = a (.wire 799 42) ∧ a (.wire 61 35) = a (.wire 799 44) ∧ a (.virt 12197) = a (.wire 799 45) ∧ a (.wire 61 35) = a (.wire 799 46) ∧ a (.wire 61 35) = a (.wire 799 48) ∧ a (.virt 12198) = a (.wire 799 49) ∧ a (.wire 61 35) = a (.wire 799 50) ∧ a (.wire 61 35) = a (.wire 799 52) ∧ a (.virt 12199) = a (.wire 799 53) ∧ a (.wire 61 35) = a (.wire 799 54) ∧ a (.wire 61 35) = a (.wire 799 56) ∧ a (.virt 12200) = a (.wire 799 57) ∧ a (.wire 61 35) = a (.wire 799 58) ∧ a (.wire 61 35) = a (.wire 799 60) ∧ a (.virt 12201) = a (.wire 799 61) ∧ a (.wire 61 35) = a (.wire 799 62) ∧ a (.wire 61 71) = a (.wire 799 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1540, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1540, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1541 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 12370) = a (.wire 799 65) ∧ a (.wire 61 71) = a (.wire 799 66) ∧ a (.wire 61 71) = a (.wire 799 68) ∧ a (.virt 12371) = a (.wire 799 69) ∧ a (.wire 61 71) = a (.wire 799 70) ∧ a (.wire 61 71) = a (.wire 799 72) ∧ a (.virt 12372) = a (.wire 799 73) ∧ a (.wire 61 71) = a (.wire 799 74) ∧ a (.wire 61 71) = a (.wire 799 76) ∧ a (.virt 12373) = a (.wire 799 77) ∧ a (.wire 61 71) = a (.wire 799 78) ∧ a (.wire 61 71) = a (.wire 800 0) ∧ a (.virt 12374) = a (.wire 800 1) ∧ a (.wire 61 71) = a (.wire 800 2) ∧ a (.wire 61 71) = a (.wire 800 4) ∧ a (.virt 12375) = a (.wire 800 5) ∧ a (.wire 61 71) = a (.wire 800 6) ∧ a (.wire 61 71) = a (.wire 800 8) ∧ a (.virt 12376) = a (.wire 800 9) ∧ a (.wire 61 71) = a (.wire 800 10) ∧ a (.wire 61 71) = a (.wire 800 12) ∧ a (.virt 12377) = a (.wire 800 13) ∧ a (.wire 61 71) = a (.wire 800 14) ∧ a (.wire 61 71) = a (.wire 800 16) ∧ a (.virt 12378) = a (.wire 800 17) ∧ a (.wire 61 71) = a (.wire 800 18) ∧ a (.wire 61 71) = a (.wire 800 20) ∧ a (.virt 12379) = a (.wire 800 21) ∧ a (.wire 61 71) = a (.wire 800 22) ∧ a (.wire 61 71) = a (.wire 800 24) ∧ a (.virt 12380) = a (.wire 800 25) ∧ a (.wire 61 71) = a (.wire 800 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1541, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1541, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1542 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 61 71) = a (.wire 800 28) ∧ a (.virt 12381) = a (.wire 800 29) ∧ a (.wire 61 71) = a (.wire 800 30) ∧ a (.wire 61 71) = a (.wire 800 32) ∧ a (.virt 12382) = a (.wire 800 33) ∧ a (.wire 61 71) = a (.wire 800 34) ∧ a (.wire 61 71) = a (.wire 800 36) ∧ a (.virt 12383) = a (.wire 800 37) ∧ a (.wire 61 71) = a (.wire 800 38) ∧ a (.wire 61 71) = a (.wire 800 40) ∧ a (.virt 12384) = a (.wire 800 41) ∧ a (.wire 61 71) = a (.wire 800 42) ∧ a (.wire 61 71) = a (.wire 800 44) ∧ a (.virt 12385) = a (.wire 800 45) ∧ a (.wire 61 71) = a (.wire 800 46) ∧ a (.wire 61 71) = a (.wire 800 48) ∧ a (.virt 12386) = a (.wire 800 49) ∧ a (.wire 61 71) = a (.wire 800 50) ∧ a (.wire 61 71) = a (.wire 800 52) ∧ a (.virt 12387) = a (.wire 800 53) ∧ a (.wire 61 71) = a (.wire 800 54) ∧ a (.wire 61 71) = a (.wire 800 56) ∧ a (.virt 12388) = a (.wire 800 57) ∧ a (.wire 61 71) = a (.wire 800 58) ∧ a (.wire 61 71) = a (.wire 800 60) ∧ a (.virt 12389) = a (.wire 800 61) ∧ a (.wire 61 71) = a (.wire 800 62) ∧ a (.wire 61 71) = a (.wire 800 64) ∧ a (.virt 12390) = a (.wire 800 65) ∧ a (.wire 61 71) = a (.wire 800 66) ∧ a (.wire 61 71) = a (.wire 800 68) ∧ a (.virt 12391) = a (.wire 800 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1542, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1542, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1543 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 61 71) = a (.wire 800 70) ∧ a (.wire 61 71) = a (.wire 800 72) ∧ a (.virt 12392) = a (.wire 800 73) ∧ a (.wire 61 71) = a (.wire 800 74) ∧ a (.wire 61 71) = a (.wire 800 76) ∧ a (.virt 12393) = a (.wire 800 77) ∧ a (.wire 61 71) = a (.wire 800 78) ∧ a (.wire 61 71) = a (.wire 801 0) ∧ a (.virt 12394) = a (.wire 801 1) ∧ a (.wire 61 71) = a (.wire 801 2) ∧ a (.wire 61 71) = a (.wire 801 4) ∧ a (.virt 12395) = a (.wire 801 5) ∧ a (.wire 61 71) = a (.wire 801 6) ∧ a (.wire 61 71) = a (.wire 801 8) ∧ a (.virt 12396) = a (.wire 801 9) ∧ a (.wire 61 71) = a (.wire 801 10) ∧ a (.wire 61 71) = a (.wire 801 12) ∧ a (.virt 12397) = a (.wire 801 13) ∧ a (.wire 61 71) = a (.wire 801 14) ∧ a (.wire 61 71) = a (.wire 801 16) ∧ a (.virt 12398) = a (.wire 801 17) ∧ a (.wire 61 71) = a (.wire 801 18) ∧ a (.wire 61 71) = a (.wire 801 20) ∧ a (.virt 12399) = a (.wire 801 21) ∧ a (.wire 61 71) = a (.wire 801 22) ∧ a (.wire 61 71) = a (.wire 801 24) ∧ a (.virt 12400) = a (.wire 801 25) ∧ a (.wire 61 71) = a (.wire 801 26) ∧ a (.wire 61 71) = a (.wire 801 28) ∧ a (.virt 12401) = a (.wire 801 29) ∧ a (.wire 61 71) = a (.wire 801 30) ∧ a (.wire 63 27) = a (.wire 801 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1543, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1543, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1544 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 12570) = a (.wire 801 33) ∧ a (.wire 63 27) = a (.wire 801 34) ∧ a (.wire 63 27) = a (.wire 801 36) ∧ a (.virt 12571) = a (.wire 801 37) ∧ a (.wire 63 27) = a (.wire 801 38) ∧ a (.wire 63 27) = a (.wire 801 40) ∧ a (.virt 12572) = a (.wire 801 41) ∧ a (.wire 63 27) = a (.wire 801 42) ∧ a (.wire 63 27) = a (.wire 801 44) ∧ a (.virt 12573) = a (.wire 801 45) ∧ a (.wire 63 27) = a (.wire 801 46) ∧ a (.wire 63 27) = a (.wire 801 48) ∧ a (.virt 12574) = a (.wire 801 49) ∧ a (.wire 63 27) = a (.wire 801 50) ∧ a (.wire 63 27) = a (.wire 801 52) ∧ a (.virt 12575) = a (.wire 801 53) ∧ a (.wire 63 27) = a (.wire 801 54) ∧ a (.wire 63 27) = a (.wire 801 56) ∧ a (.virt 12576) = a (.wire 801 57) ∧ a (.wire 63 27) = a (.wire 801 58) ∧ a (.wire 63 27) = a (.wire 801 60) ∧ a (.virt 12577) = a (.wire 801 61) ∧ a (.wire 63 27) = a (.wire 801 62) ∧ a (.wire 63 27) = a (.wire 801 64) ∧ a (.virt 12578) = a (.wire 801 65) ∧ a (.wire 63 27) = a (.wire 801 66) ∧ a (.wire 63 27) = a (.wire 801 68) ∧ a (.virt 12579) = a (.wire 801 69) ∧ a (.wire 63 27) = a (.wire 801 70) ∧ a (.wire 63 27) = a (.wire 801 72) ∧ a (.virt 12580) = a (.wire 801 73) ∧ a (.wire 63 27) = a (.wire 801 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1544, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1544, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1545 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 63 27) = a (.wire 801 76) ∧ a (.virt 12581) = a (.wire 801 77) ∧ a (.wire 63 27) = a (.wire 801 78) ∧ a (.wire 63 27) = a (.wire 802 0) ∧ a (.virt 12582) = a (.wire 802 1) ∧ a (.wire 63 27) = a (.wire 802 2) ∧ a (.wire 63 27) = a (.wire 802 4) ∧ a (.virt 12583) = a (.wire 802 5) ∧ a (.wire 63 27) = a (.wire 802 6) ∧ a (.wire 63 27) = a (.wire 802 8) ∧ a (.virt 12584) = a (.wire 802 9) ∧ a (.wire 63 27) = a (.wire 802 10) ∧ a (.wire 63 27) = a (.wire 802 12) ∧ a (.virt 12585) = a (.wire 802 13) ∧ a (.wire 63 27) = a (.wire 802 14) ∧ a (.wire 63 27) = a (.wire 802 16) ∧ a (.virt 12586) = a (.wire 802 17) ∧ a (.wire 63 27) = a (.wire 802 18) ∧ a (.wire 63 27) = a (.wire 802 20) ∧ a (.virt 12587) = a (.wire 802 21) ∧ a (.wire 63 27) = a (.wire 802 22) ∧ a (.wire 63 27) = a (.wire 802 24) ∧ a (.virt 12588) = a (.wire 802 25) ∧ a (.wire 63 27) = a (.wire 802 26) ∧ a (.wire 63 27) = a (.wire 802 28) ∧ a (.virt 12589) = a (.wire 802 29) ∧ a (.wire 63 27) = a (.wire 802 30) ∧ a (.wire 63 27) = a (.wire 802 32) ∧ a (.virt 12590) = a (.wire 802 33) ∧ a (.wire 63 27) = a (.wire 802 34) ∧ a (.wire 63 27) = a (.wire 802 36) ∧ a (.virt 12591) = a (.wire 802 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1545, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1545, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1546 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 63 27) = a (.wire 802 38) ∧ a (.wire 63 27) = a (.wire 802 40) ∧ a (.virt 12592) = a (.wire 802 41) ∧ a (.wire 63 27) = a (.wire 802 42) ∧ a (.wire 63 27) = a (.wire 802 44) ∧ a (.virt 12593) = a (.wire 802 45) ∧ a (.wire 63 27) = a (.wire 802 46) ∧ a (.wire 63 27) = a (.wire 802 48) ∧ a (.virt 12594) = a (.wire 802 49) ∧ a (.wire 63 27) = a (.wire 802 50) ∧ a (.wire 63 27) = a (.wire 802 52) ∧ a (.virt 12595) = a (.wire 802 53) ∧ a (.wire 63 27) = a (.wire 802 54) ∧ a (.wire 63 27) = a (.wire 802 56) ∧ a (.virt 12596) = a (.wire 802 57) ∧ a (.wire 63 27) = a (.wire 802 58) ∧ a (.wire 63 27) = a (.wire 802 60) ∧ a (.virt 12597) = a (.wire 802 61) ∧ a (.wire 63 27) = a (.wire 802 62) ∧ a (.wire 63 27) = a (.wire 802 64) ∧ a (.virt 12598) = a (.wire 802 65) ∧ a (.wire 63 27) = a (.wire 802 66) ∧ a (.wire 63 27) = a (.wire 802 68) ∧ a (.virt 12599) = a (.wire 802 69) ∧ a (.wire 63 27) = a (.wire 802 70) ∧ a (.wire 63 27) = a (.wire 802 72) ∧ a (.virt 12600) = a (.wire 802 73) ∧ a (.wire 63 27) = a (.wire 802 74) ∧ a (.wire 63 27) = a (.wire 802 76) ∧ a (.virt 12601) = a (.wire 802 77) ∧ a (.wire 63 27) = a (.wire 802 78) ∧ a (.wire 63 63) = a (.wire 803 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1546, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1546, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1547 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 12770) = a (.wire 803 1) ∧ a (.wire 63 63) = a (.wire 803 2) ∧ a (.wire 63 63) = a (.wire 803 4) ∧ a (.virt 12771) = a (.wire 803 5) ∧ a (.wire 63 63) = a (.wire 803 6) ∧ a (.wire 63 63) = a (.wire 803 8) ∧ a (.virt 12772) = a (.wire 803 9) ∧ a (.wire 63 63) = a (.wire 803 10) ∧ a (.wire 63 63) = a (.wire 803 12) ∧ a (.virt 12773) = a (.wire 803 13) ∧ a (.wire 63 63) = a (.wire 803 14) ∧ a (.wire 63 63) = a (.wire 803 16) ∧ a (.virt 12774) = a (.wire 803 17) ∧ a (.wire 63 63) = a (.wire 803 18) ∧ a (.wire 63 63) = a (.wire 803 20) ∧ a (.virt 12775) = a (.wire 803 21) ∧ a (.wire 63 63) = a (.wire 803 22) ∧ a (.wire 63 63) = a (.wire 803 24) ∧ a (.virt 12776) = a (.wire 803 25) ∧ a (.wire 63 63) = a (.wire 803 26) ∧ a (.wire 63 63) = a (.wire 803 28) ∧ a (.virt 12777) = a (.wire 803 29) ∧ a (.wire 63 63) = a (.wire 803 30) ∧ a (.wire 63 63) = a (.wire 803 32) ∧ a (.virt 12778) = a (.wire 803 33) ∧ a (.wire 63 63) = a (.wire 803 34) ∧ a (.wire 63 63) = a (.wire 803 36) ∧ a (.virt 12779) = a (.wire 803 37) ∧ a (.wire 63 63) = a (.wire 803 38) ∧ a (.wire 63 63) = a (.wire 803 40) ∧ a (.virt 12780) = a (.wire 803 41) ∧ a (.wire 63 63) = a (.wire 803 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1547, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1547, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1548 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 63 63) = a (.wire 803 44) ∧ a (.virt 12781) = a (.wire 803 45) ∧ a (.wire 63 63) = a (.wire 803 46) ∧ a (.wire 63 63) = a (.wire 803 48) ∧ a (.virt 12782) = a (.wire 803 49) ∧ a (.wire 63 63) = a (.wire 803 50) ∧ a (.wire 63 63) = a (.wire 803 52) ∧ a (.virt 12783) = a (.wire 803 53) ∧ a (.wire 63 63) = a (.wire 803 54) ∧ a (.wire 63 63) = a (.wire 803 56) ∧ a (.virt 12784) = a (.wire 803 57) ∧ a (.wire 63 63) = a (.wire 803 58) ∧ a (.wire 63 63) = a (.wire 803 60) ∧ a (.virt 12785) = a (.wire 803 61) ∧ a (.wire 63 63) = a (.wire 803 62) ∧ a (.wire 63 63) = a (.wire 803 64) ∧ a (.virt 12786) = a (.wire 803 65) ∧ a (.wire 63 63) = a (.wire 803 66) ∧ a (.wire 63 63) = a (.wire 803 68) ∧ a (.virt 12787) = a (.wire 803 69) ∧ a (.wire 63 63) = a (.wire 803 70) ∧ a (.wire 63 63) = a (.wire 803 72) ∧ a (.virt 12788) = a (.wire 803 73) ∧ a (.wire 63 63) = a (.wire 803 74) ∧ a (.wire 63 63) = a (.wire 803 76) ∧ a (.virt 12789) = a (.wire 803 77) ∧ a (.wire 63 63) = a (.wire 803 78) ∧ a (.wire 63 63) = a (.wire 804 0) ∧ a (.virt 12790) = a (.wire 804 1) ∧ a (.wire 63 63) = a (.wire 804 2) ∧ a (.wire 63 63) = a (.wire 804 4) ∧ a (.virt 12791) = a (.wire 804 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1548, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1548, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1549 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 63 63) = a (.wire 804 6) ∧ a (.wire 63 63) = a (.wire 804 8) ∧ a (.virt 12792) = a (.wire 804 9) ∧ a (.wire 63 63) = a (.wire 804 10) ∧ a (.wire 63 63) = a (.wire 804 12) ∧ a (.virt 12793) = a (.wire 804 13) ∧ a (.wire 63 63) = a (.wire 804 14) ∧ a (.wire 63 63) = a (.wire 804 16) ∧ a (.virt 12794) = a (.wire 804 17) ∧ a (.wire 63 63) = a (.wire 804 18) ∧ a (.wire 63 63) = a (.wire 804 20) ∧ a (.virt 12795) = a (.wire 804 21) ∧ a (.wire 63 63) = a (.wire 804 22) ∧ a (.wire 63 63) = a (.wire 804 24) ∧ a (.virt 12796) = a (.wire 804 25) ∧ a (.wire 63 63) = a (.wire 804 26) ∧ a (.wire 63 63) = a (.wire 804 28) ∧ a (.virt 12797) = a (.wire 804 29) ∧ a (.wire 63 63) = a (.wire 804 30) ∧ a (.wire 63 63) = a (.wire 804 32) ∧ a (.virt 12798) = a (.wire 804 33) ∧ a (.wire 63 63) = a (.wire 804 34) ∧ a (.wire 63 63) = a (.wire 804 36) ∧ a (.virt 12799) = a (.wire 804 37) ∧ a (.wire 63 63) = a (.wire 804 38) ∧ a (.wire 63 63) = a (.wire 804 40) ∧ a (.virt 12800) = a (.wire 804 41) ∧ a (.wire 63 63) = a (.wire 804 42) ∧ a (.wire 63 63) = a (.wire 804 44) ∧ a (.virt 12801) = a (.wire 804 45) ∧ a (.wire 63 63) = a (.wire 804 46) ∧ a (.wire 66 19) = a (.wire 804 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1549, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1549, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1550 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 12970) = a (.wire 804 49) ∧ a (.wire 66 19) = a (.wire 804 50) ∧ a (.wire 66 19) = a (.wire 804 52) ∧ a (.virt 12971) = a (.wire 804 53) ∧ a (.wire 66 19) = a (.wire 804 54) ∧ a (.wire 66 19) = a (.wire 804 56) ∧ a (.virt 12972) = a (.wire 804 57) ∧ a (.wire 66 19) = a (.wire 804 58) ∧ a (.wire 66 19) = a (.wire 804 60) ∧ a (.virt 12973) = a (.wire 804 61) ∧ a (.wire 66 19) = a (.wire 804 62) ∧ a (.wire 66 19) = a (.wire 804 64) ∧ a (.virt 12974) = a (.wire 804 65) ∧ a (.wire 66 19) = a (.wire 804 66) ∧ a (.wire 66 19) = a (.wire 804 68) ∧ a (.virt 12975) = a (.wire 804 69) ∧ a (.wire 66 19) = a (.wire 804 70) ∧ a (.wire 66 19) = a (.wire 804 72) ∧ a (.virt 12976) = a (.wire 804 73) ∧ a (.wire 66 19) = a (.wire 804 74) ∧ a (.wire 66 19) = a (.wire 804 76) ∧ a (.virt 12977) = a (.wire 804 77) ∧ a (.wire 66 19) = a (.wire 804 78) ∧ a (.wire 66 19) = a (.wire 805 0) ∧ a (.virt 12978) = a (.wire 805 1) ∧ a (.wire 66 19) = a (.wire 805 2) ∧ a (.wire 66 19) = a (.wire 805 4) ∧ a (.virt 12979) = a (.wire 805 5) ∧ a (.wire 66 19) = a (.wire 805 6) ∧ a (.wire 66 19) = a (.wire 805 8) ∧ a (.virt 12980) = a (.wire 805 9) ∧ a (.wire 66 19) = a (.wire 805 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1550, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1550, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1551 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 66 19) = a (.wire 805 12) ∧ a (.virt 12981) = a (.wire 805 13) ∧ a (.wire 66 19) = a (.wire 805 14) ∧ a (.wire 66 19) = a (.wire 805 16) ∧ a (.virt 12982) = a (.wire 805 17) ∧ a (.wire 66 19) = a (.wire 805 18) ∧ a (.wire 66 19) = a (.wire 805 20) ∧ a (.virt 12983) = a (.wire 805 21) ∧ a (.wire 66 19) = a (.wire 805 22) ∧ a (.wire 66 19) = a (.wire 805 24) ∧ a (.virt 12984) = a (.wire 805 25) ∧ a (.wire 66 19) = a (.wire 805 26) ∧ a (.wire 66 19) = a (.wire 805 28) ∧ a (.virt 12985) = a (.wire 805 29) ∧ a (.wire 66 19) = a (.wire 805 30) ∧ a (.wire 66 19) = a (.wire 805 32) ∧ a (.virt 12986) = a (.wire 805 33) ∧ a (.wire 66 19) = a (.wire 805 34) ∧ a (.wire 66 19) = a (.wire 805 36) ∧ a (.virt 12987) = a (.wire 805 37) ∧ a (.wire 66 19) = a (.wire 805 38) ∧ a (.wire 66 19) = a (.wire 805 40) ∧ a (.virt 12988) = a (.wire 805 41) ∧ a (.wire 66 19) = a (.wire 805 42) ∧ a (.wire 66 19) = a (.wire 805 44) ∧ a (.virt 12989) = a (.wire 805 45) ∧ a (.wire 66 19) = a (.wire 805 46) ∧ a (.wire 66 19) = a (.wire 805 48) ∧ a (.virt 12990) = a (.wire 805 49) ∧ a (.wire 66 19) = a (.wire 805 50) ∧ a (.wire 66 19) = a (.wire 805 52) ∧ a (.virt 12991) = a (.wire 805 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1551, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1551, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1552 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 66 19) = a (.wire 805 54) ∧ a (.wire 66 19) = a (.wire 805 56) ∧ a (.virt 12992) = a (.wire 805 57) ∧ a (.wire 66 19) = a (.wire 805 58) ∧ a (.wire 66 19) = a (.wire 805 60) ∧ a (.virt 12993) = a (.wire 805 61) ∧ a (.wire 66 19) = a (.wire 805 62) ∧ a (.wire 66 19) = a (.wire 805 64) ∧ a (.virt 12994) = a (.wire 805 65) ∧ a (.wire 66 19) = a (.wire 805 66) ∧ a (.wire 66 19) = a (.wire 805 68) ∧ a (.virt 12995) = a (.wire 805 69) ∧ a (.wire 66 19) = a (.wire 805 70) ∧ a (.wire 66 19) = a (.wire 805 72) ∧ a (.virt 12996) = a (.wire 805 73) ∧ a (.wire 66 19) = a (.wire 805 74) ∧ a (.wire 66 19) = a (.wire 805 76) ∧ a (.virt 12997) = a (.wire 805 77) ∧ a (.wire 66 19) = a (.wire 805 78) ∧ a (.wire 66 19) = a (.wire 806 0) ∧ a (.virt 12998) = a (.wire 806 1) ∧ a (.wire 66 19) = a (.wire 806 2) ∧ a (.wire 66 19) = a (.wire 806 4) ∧ a (.virt 12999) = a (.wire 806 5) ∧ a (.wire 66 19) = a (.wire 806 6) ∧ a (.wire 66 19) = a (.wire 806 8) ∧ a (.virt 13000) = a (.wire 806 9) ∧ a (.wire 66 19) = a (.wire 806 10) ∧ a (.wire 66 19) = a (.wire 806 12) ∧ a (.virt 13001) = a (.wire 806 13) ∧ a (.wire 66 19) = a (.wire 806 14) ∧ a (.wire 66 55) = a (.wire 806 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1552, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1552, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1553 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 13170) = a (.wire 806 17) ∧ a (.wire 66 55) = a (.wire 806 18) ∧ a (.wire 66 55) = a (.wire 806 20) ∧ a (.virt 13171) = a (.wire 806 21) ∧ a (.wire 66 55) = a (.wire 806 22) ∧ a (.wire 66 55) = a (.wire 806 24) ∧ a (.virt 13172) = a (.wire 806 25) ∧ a (.wire 66 55) = a (.wire 806 26) ∧ a (.wire 66 55) = a (.wire 806 28) ∧ a (.virt 13173) = a (.wire 806 29) ∧ a (.wire 66 55) = a (.wire 806 30) ∧ a (.wire 66 55) = a (.wire 806 32) ∧ a (.virt 13174) = a (.wire 806 33) ∧ a (.wire 66 55) = a (.wire 806 34) ∧ a (.wire 66 55) = a (.wire 806 36) ∧ a (.virt 13175) = a (.wire 806 37) ∧ a (.wire 66 55) = a (.wire 806 38) ∧ a (.wire 66 55) = a (.wire 806 40) ∧ a (.virt 13176) = a (.wire 806 41) ∧ a (.wire 66 55) = a (.wire 806 42) ∧ a (.wire 66 55) = a (.wire 806 44) ∧ a (.virt 13177) = a (.wire 806 45) ∧ a (.wire 66 55) = a (.wire 806 46) ∧ a (.wire 66 55) = a (.wire 806 48) ∧ a (.virt 13178) = a (.wire 806 49) ∧ a (.wire 66 55) = a (.wire 806 50) ∧ a (.wire 66 55) = a (.wire 806 52) ∧ a (.virt 13179) = a (.wire 806 53) ∧ a (.wire 66 55) = a (.wire 806 54) ∧ a (.wire 66 55) = a (.wire 806 56) ∧ a (.virt 13180) = a (.wire 806 57) ∧ a (.wire 66 55) = a (.wire 806 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1553, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1553, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1554 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 66 55) = a (.wire 806 60) ∧ a (.virt 13181) = a (.wire 806 61) ∧ a (.wire 66 55) = a (.wire 806 62) ∧ a (.wire 66 55) = a (.wire 806 64) ∧ a (.virt 13182) = a (.wire 806 65) ∧ a (.wire 66 55) = a (.wire 806 66) ∧ a (.wire 66 55) = a (.wire 806 68) ∧ a (.virt 13183) = a (.wire 806 69) ∧ a (.wire 66 55) = a (.wire 806 70) ∧ a (.wire 66 55) = a (.wire 806 72) ∧ a (.virt 13184) = a (.wire 806 73) ∧ a (.wire 66 55) = a (.wire 806 74) ∧ a (.wire 66 55) = a (.wire 806 76) ∧ a (.virt 13185) = a (.wire 806 77) ∧ a (.wire 66 55) = a (.wire 806 78) ∧ a (.wire 66 55) = a (.wire 807 0) ∧ a (.virt 13186) = a (.wire 807 1) ∧ a (.wire 66 55) = a (.wire 807 2) ∧ a (.wire 66 55) = a (.wire 807 4) ∧ a (.virt 13187) = a (.wire 807 5) ∧ a (.wire 66 55) = a (.wire 807 6) ∧ a (.wire 66 55) = a (.wire 807 8) ∧ a (.virt 13188) = a (.wire 807 9) ∧ a (.wire 66 55) = a (.wire 807 10) ∧ a (.wire 66 55) = a (.wire 807 12) ∧ a (.virt 13189) = a (.wire 807 13) ∧ a (.wire 66 55) = a (.wire 807 14) ∧ a (.wire 66 55) = a (.wire 807 16) ∧ a (.virt 13190) = a (.wire 807 17) ∧ a (.wire 66 55) = a (.wire 807 18) ∧ a (.wire 66 55) = a (.wire 807 20) ∧ a (.virt 13191) = a (.wire 807 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1554, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1554, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1555 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 66 55) = a (.wire 807 22) ∧ a (.wire 66 55) = a (.wire 807 24) ∧ a (.virt 13192) = a (.wire 807 25) ∧ a (.wire 66 55) = a (.wire 807 26) ∧ a (.wire 66 55) = a (.wire 807 28) ∧ a (.virt 13193) = a (.wire 807 29) ∧ a (.wire 66 55) = a (.wire 807 30) ∧ a (.wire 66 55) = a (.wire 807 32) ∧ a (.virt 13194) = a (.wire 807 33) ∧ a (.wire 66 55) = a (.wire 807 34) ∧ a (.wire 66 55) = a (.wire 807 36) ∧ a (.virt 13195) = a (.wire 807 37) ∧ a (.wire 66 55) = a (.wire 807 38) ∧ a (.wire 66 55) = a (.wire 807 40) ∧ a (.virt 13196) = a (.wire 807 41) ∧ a (.wire 66 55) = a (.wire 807 42) ∧ a (.wire 66 55) = a (.wire 807 44) ∧ a (.virt 13197) = a (.wire 807 45) ∧ a (.wire 66 55) = a (.wire 807 46) ∧ a (.wire 66 55) = a (.wire 807 48) ∧ a (.virt 13198) = a (.wire 807 49) ∧ a (.wire 66 55) = a (.wire 807 50) ∧ a (.wire 66 55) = a (.wire 807 52) ∧ a (.virt 13199) = a (.wire 807 53) ∧ a (.wire 66 55) = a (.wire 807 54) ∧ a (.wire 66 55) = a (.wire 807 56) ∧ a (.virt 13200) = a (.wire 807 57) ∧ a (.wire 66 55) = a (.wire 807 58) ∧ a (.wire 66 55) = a (.wire 807 60) ∧ a (.virt 13201) = a (.wire 807 61) ∧ a (.wire 66 55) = a (.wire 807 62) ∧ a (.wire 68 11) = a (.wire 807 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1555, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1555, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1556 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 13370) = a (.wire 807 65) ∧ a (.wire 68 11) = a (.wire 807 66) ∧ a (.wire 68 11) = a (.wire 807 68) ∧ a (.virt 13371) = a (.wire 807 69) ∧ a (.wire 68 11) = a (.wire 807 70) ∧ a (.wire 68 11) = a (.wire 807 72) ∧ a (.virt 13372) = a (.wire 807 73) ∧ a (.wire 68 11) = a (.wire 807 74) ∧ a (.wire 68 11) = a (.wire 807 76) ∧ a (.virt 13373) = a (.wire 807 77) ∧ a (.wire 68 11) = a (.wire 807 78) ∧ a (.wire 68 11) = a (.wire 808 0) ∧ a (.virt 13374) = a (.wire 808 1) ∧ a (.wire 68 11) = a (.wire 808 2) ∧ a (.wire 68 11) = a (.wire 808 4) ∧ a (.virt 13375) = a (.wire 808 5) ∧ a (.wire 68 11) = a (.wire 808 6) ∧ a (.wire 68 11) = a (.wire 808 8) ∧ a (.virt 13376) = a (.wire 808 9) ∧ a (.wire 68 11) = a (.wire 808 10) ∧ a (.wire 68 11) = a (.wire 808 12) ∧ a (.virt 13377) = a (.wire 808 13) ∧ a (.wire 68 11) = a (.wire 808 14) ∧ a (.wire 68 11) = a (.wire 808 16) ∧ a (.virt 13378) = a (.wire 808 17) ∧ a (.wire 68 11) = a (.wire 808 18) ∧ a (.wire 68 11) = a (.wire 808 20) ∧ a (.virt 13379) = a (.wire 808 21) ∧ a (.wire 68 11) = a (.wire 808 22) ∧ a (.wire 68 11) = a (.wire 808 24) ∧ a (.virt 13380) = a (.wire 808 25) ∧ a (.wire 68 11) = a (.wire 808 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1556, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1556, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1557 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 68 11) = a (.wire 808 28) ∧ a (.virt 13381) = a (.wire 808 29) ∧ a (.wire 68 11) = a (.wire 808 30) ∧ a (.wire 68 11) = a (.wire 808 32) ∧ a (.virt 13382) = a (.wire 808 33) ∧ a (.wire 68 11) = a (.wire 808 34) ∧ a (.wire 68 11) = a (.wire 808 36) ∧ a (.virt 13383) = a (.wire 808 37) ∧ a (.wire 68 11) = a (.wire 808 38) ∧ a (.wire 68 11) = a (.wire 808 40) ∧ a (.virt 13384) = a (.wire 808 41) ∧ a (.wire 68 11) = a (.wire 808 42) ∧ a (.wire 68 11) = a (.wire 808 44) ∧ a (.virt 13385) = a (.wire 808 45) ∧ a (.wire 68 11) = a (.wire 808 46) ∧ a (.wire 68 11) = a (.wire 808 48) ∧ a (.virt 13386) = a (.wire 808 49) ∧ a (.wire 68 11) = a (.wire 808 50) ∧ a (.wire 68 11) = a (.wire 808 52) ∧ a (.virt 13387) = a (.wire 808 53) ∧ a (.wire 68 11) = a (.wire 808 54) ∧ a (.wire 68 11) = a (.wire 808 56) ∧ a (.virt 13388) = a (.wire 808 57) ∧ a (.wire 68 11) = a (.wire 808 58) ∧ a (.wire 68 11) = a (.wire 808 60) ∧ a (.virt 13389) = a (.wire 808 61) ∧ a (.wire 68 11) = a (.wire 808 62) ∧ a (.wire 68 11) = a (.wire 808 64) ∧ a (.virt 13390) = a (.wire 808 65) ∧ a (.wire 68 11) = a (.wire 808 66) ∧ a (.wire 68 11) = a (.wire 808 68) ∧ a (.virt 13391) = a (.wire 808 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1557, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1557, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1558 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 68 11) = a (.wire 808 70) ∧ a (.wire 68 11) = a (.wire 808 72) ∧ a (.virt 13392) = a (.wire 808 73) ∧ a (.wire 68 11) = a (.wire 808 74) ∧ a (.wire 68 11) = a (.wire 808 76) ∧ a (.virt 13393) = a (.wire 808 77) ∧ a (.wire 68 11) = a (.wire 808 78) ∧ a (.wire 68 11) = a (.wire 809 0) ∧ a (.virt 13394) = a (.wire 809 1) ∧ a (.wire 68 11) = a (.wire 809 2) ∧ a (.wire 68 11) = a (.wire 809 4) ∧ a (.virt 13395) = a (.wire 809 5) ∧ a (.wire 68 11) = a (.wire 809 6) ∧ a (.wire 68 11) = a (.wire 809 8) ∧ a (.virt 13396) = a (.wire 809 9) ∧ a (.wire 68 11) = a (.wire 809 10) ∧ a (.wire 68 11) = a (.wire 809 12) ∧ a (.virt 13397) = a (.wire 809 13) ∧ a (.wire 68 11) = a (.wire 809 14) ∧ a (.wire 68 11) = a (.wire 809 16) ∧ a (.virt 13398) = a (.wire 809 17) ∧ a (.wire 68 11) = a (.wire 809 18) ∧ a (.wire 68 11) = a (.wire 809 20) ∧ a (.virt 13399) = a (.wire 809 21) ∧ a (.wire 68 11) = a (.wire 809 22) ∧ a (.wire 68 11) = a (.wire 809 24) ∧ a (.virt 13400) = a (.wire 809 25) ∧ a (.wire 68 11) = a (.wire 809 26) ∧ a (.wire 68 11) = a (.wire 809 28) ∧ a (.virt 13401) = a (.wire 809 29) ∧ a (.wire 68 11) = a (.wire 809 30) ∧ a (.wire 68 47) = a (.wire 809 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1558, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1558, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1559 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 13570) = a (.wire 809 33) ∧ a (.wire 68 47) = a (.wire 809 34) ∧ a (.wire 68 47) = a (.wire 809 36) ∧ a (.virt 13571) = a (.wire 809 37) ∧ a (.wire 68 47) = a (.wire 809 38) ∧ a (.wire 68 47) = a (.wire 809 40) ∧ a (.virt 13572) = a (.wire 809 41) ∧ a (.wire 68 47) = a (.wire 809 42) ∧ a (.wire 68 47) = a (.wire 809 44) ∧ a (.virt 13573) = a (.wire 809 45) ∧ a (.wire 68 47) = a (.wire 809 46) ∧ a (.wire 68 47) = a (.wire 809 48) ∧ a (.virt 13574) = a (.wire 809 49) ∧ a (.wire 68 47) = a (.wire 809 50) ∧ a (.wire 68 47) = a (.wire 809 52) ∧ a (.virt 13575) = a (.wire 809 53) ∧ a (.wire 68 47) = a (.wire 809 54) ∧ a (.wire 68 47) = a (.wire 809 56) ∧ a (.virt 13576) = a (.wire 809 57) ∧ a (.wire 68 47) = a (.wire 809 58) ∧ a (.wire 68 47) = a (.wire 809 60) ∧ a (.virt 13577) = a (.wire 809 61) ∧ a (.wire 68 47) = a (.wire 809 62) ∧ a (.wire 68 47) = a (.wire 809 64) ∧ a (.virt 13578) = a (.wire 809 65) ∧ a (.wire 68 47) = a (.wire 809 66) ∧ a (.wire 68 47) = a (.wire 809 68) ∧ a (.virt 13579) = a (.wire 809 69) ∧ a (.wire 68 47) = a (.wire 809 70) ∧ a (.wire 68 47) = a (.wire 809 72) ∧ a (.virt 13580) = a (.wire 809 73) ∧ a (.wire 68 47) = a (.wire 809 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1559, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1559, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1560 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 68 47) = a (.wire 809 76) ∧ a (.virt 13581) = a (.wire 809 77) ∧ a (.wire 68 47) = a (.wire 809 78) ∧ a (.wire 68 47) = a (.wire 810 0) ∧ a (.virt 13582) = a (.wire 810 1) ∧ a (.wire 68 47) = a (.wire 810 2) ∧ a (.wire 68 47) = a (.wire 810 4) ∧ a (.virt 13583) = a (.wire 810 5) ∧ a (.wire 68 47) = a (.wire 810 6) ∧ a (.wire 68 47) = a (.wire 810 8) ∧ a (.virt 13584) = a (.wire 810 9) ∧ a (.wire 68 47) = a (.wire 810 10) ∧ a (.wire 68 47) = a (.wire 810 12) ∧ a (.virt 13585) = a (.wire 810 13) ∧ a (.wire 68 47) = a (.wire 810 14) ∧ a (.wire 68 47) = a (.wire 810 16) ∧ a (.virt 13586) = a (.wire 810 17) ∧ a (.wire 68 47) = a (.wire 810 18) ∧ a (.wire 68 47) = a (.wire 810 20) ∧ a (.virt 13587) = a (.wire 810 21) ∧ a (.wire 68 47) = a (.wire 810 22) ∧ a (.wire 68 47) = a (.wire 810 24) ∧ a (.virt 13588) = a (.wire 810 25) ∧ a (.wire 68 47) = a (.wire 810 26) ∧ a (.wire 68 47) = a (.wire 810 28) ∧ a (.virt 13589) = a (.wire 810 29) ∧ a (.wire 68 47) = a (.wire 810 30) ∧ a (.wire 68 47) = a (.wire 810 32) ∧ a (.virt 13590) = a (.wire 810 33) ∧ a (.wire 68 47) = a (.wire 810 34) ∧ a (.wire 68 47) = a (.wire 810 36) ∧ a (.virt 13591) = a (.wire 810 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1560, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1560, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1561 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 68 47) = a (.wire 810 38) ∧ a (.wire 68 47) = a (.wire 810 40) ∧ a (.virt 13592) = a (.wire 810 41) ∧ a (.wire 68 47) = a (.wire 810 42) ∧ a (.wire 68 47) = a (.wire 810 44) ∧ a (.virt 13593) = a (.wire 810 45) ∧ a (.wire 68 47) = a (.wire 810 46) ∧ a (.wire 68 47) = a (.wire 810 48) ∧ a (.virt 13594) = a (.wire 810 49) ∧ a (.wire 68 47) = a (.wire 810 50) ∧ a (.wire 68 47) = a (.wire 810 52) ∧ a (.virt 13595) = a (.wire 810 53) ∧ a (.wire 68 47) = a (.wire 810 54) ∧ a (.wire 68 47) = a (.wire 810 56) ∧ a (.virt 13596) = a (.wire 810 57) ∧ a (.wire 68 47) = a (.wire 810 58) ∧ a (.wire 68 47) = a (.wire 810 60) ∧ a (.virt 13597) = a (.wire 810 61) ∧ a (.wire 68 47) = a (.wire 810 62) ∧ a (.wire 68 47) = a (.wire 810 64) ∧ a (.virt 13598) = a (.wire 810 65) ∧ a (.wire 68 47) = a (.wire 810 66) ∧ a (.wire 68 47) = a (.wire 810 68) ∧ a (.virt 13599) = a (.wire 810 69) ∧ a (.wire 68 47) = a (.wire 810 70) ∧ a (.wire 68 47) = a (.wire 810 72) ∧ a (.virt 13600) = a (.wire 810 73) ∧ a (.wire 68 47) = a (.wire 810 74) ∧ a (.wire 68 47) = a (.wire 810 76) ∧ a (.virt 13601) = a (.wire 810 77) ∧ a (.wire 68 47) = a (.wire 810 78) ∧ a (.wire 70 3) = a (.wire 811 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1561, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1561, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1562 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 13770) = a (.wire 811 1) ∧ a (.wire 70 3) = a (.wire 811 2) ∧ a (.wire 70 3) = a (.wire 811 4) ∧ a (.virt 13771) = a (.wire 811 5) ∧ a (.wire 70 3) = a (.wire 811 6) ∧ a (.wire 70 3) = a (.wire 811 8) ∧ a (.virt 13772) = a (.wire 811 9) ∧ a (.wire 70 3) = a (.wire 811 10) ∧ a (.wire 70 3) = a (.wire 811 12) ∧ a (.virt 13773) = a (.wire 811 13) ∧ a (.wire 70 3) = a (.wire 811 14) ∧ a (.wire 70 3) = a (.wire 811 16) ∧ a (.virt 13774) = a (.wire 811 17) ∧ a (.wire 70 3) = a (.wire 811 18) ∧ a (.wire 70 3) = a (.wire 811 20) ∧ a (.virt 13775) = a (.wire 811 21) ∧ a (.wire 70 3) = a (.wire 811 22) ∧ a (.wire 70 3) = a (.wire 811 24) ∧ a (.virt 13776) = a (.wire 811 25) ∧ a (.wire 70 3) = a (.wire 811 26) ∧ a (.wire 70 3) = a (.wire 811 28) ∧ a (.virt 13777) = a (.wire 811 29) ∧ a (.wire 70 3) = a (.wire 811 30) ∧ a (.wire 70 3) = a (.wire 811 32) ∧ a (.virt 13778) = a (.wire 811 33) ∧ a (.wire 70 3) = a (.wire 811 34) ∧ a (.wire 70 3) = a (.wire 811 36) ∧ a (.virt 13779) = a (.wire 811 37) ∧ a (.wire 70 3) = a (.wire 811 38) ∧ a (.wire 70 3) = a (.wire 811 40) ∧ a (.virt 13780) = a (.wire 811 41) ∧ a (.wire 70 3) = a (.wire 811 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1562, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1562, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1563 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 70 3) = a (.wire 811 44) ∧ a (.virt 13781) = a (.wire 811 45) ∧ a (.wire 70 3) = a (.wire 811 46) ∧ a (.wire 70 3) = a (.wire 811 48) ∧ a (.virt 13782) = a (.wire 811 49) ∧ a (.wire 70 3) = a (.wire 811 50) ∧ a (.wire 70 3) = a (.wire 811 52) ∧ a (.virt 13783) = a (.wire 811 53) ∧ a (.wire 70 3) = a (.wire 811 54) ∧ a (.wire 70 3) = a (.wire 811 56) ∧ a (.virt 13784) = a (.wire 811 57) ∧ a (.wire 70 3) = a (.wire 811 58) ∧ a (.wire 70 3) = a (.wire 811 60) ∧ a (.virt 13785) = a (.wire 811 61) ∧ a (.wire 70 3) = a (.wire 811 62) ∧ a (.wire 70 3) = a (.wire 811 64) ∧ a (.virt 13786) = a (.wire 811 65) ∧ a (.wire 70 3) = a (.wire 811 66) ∧ a (.wire 70 3) = a (.wire 811 68) ∧ a (.virt 13787) = a (.wire 811 69) ∧ a (.wire 70 3) = a (.wire 811 70) ∧ a (.wire 70 3) = a (.wire 811 72) ∧ a (.virt 13788) = a (.wire 811 73) ∧ a (.wire 70 3) = a (.wire 811 74) ∧ a (.wire 70 3) = a (.wire 811 76) ∧ a (.virt 13789) = a (.wire 811 77) ∧ a (.wire 70 3) = a (.wire 811 78) ∧ a (.wire 70 3) = a (.wire 812 0) ∧ a (.virt 13790) = a (.wire 812 1) ∧ a (.wire 70 3) = a (.wire 812 2) ∧ a (.wire 70 3) = a (.wire 812 4) ∧ a (.virt 13791) = a (.wire 812 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1563, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1563, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1564 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 70 3) = a (.wire 812 6) ∧ a (.wire 70 3) = a (.wire 812 8) ∧ a (.virt 13792) = a (.wire 812 9) ∧ a (.wire 70 3) = a (.wire 812 10) ∧ a (.wire 70 3) = a (.wire 812 12) ∧ a (.virt 13793) = a (.wire 812 13) ∧ a (.wire 70 3) = a (.wire 812 14) ∧ a (.wire 70 3) = a (.wire 812 16) ∧ a (.virt 13794) = a (.wire 812 17) ∧ a (.wire 70 3) = a (.wire 812 18) ∧ a (.wire 70 3) = a (.wire 812 20) ∧ a (.virt 13795) = a (.wire 812 21) ∧ a (.wire 70 3) = a (.wire 812 22) ∧ a (.wire 70 3) = a (.wire 812 24) ∧ a (.virt 13796) = a (.wire 812 25) ∧ a (.wire 70 3) = a (.wire 812 26) ∧ a (.wire 70 3) = a (.wire 812 28) ∧ a (.virt 13797) = a (.wire 812 29) ∧ a (.wire 70 3) = a (.wire 812 30) ∧ a (.wire 70 3) = a (.wire 812 32) ∧ a (.virt 13798) = a (.wire 812 33) ∧ a (.wire 70 3) = a (.wire 812 34) ∧ a (.wire 70 3) = a (.wire 812 36) ∧ a (.virt 13799) = a (.wire 812 37) ∧ a (.wire 70 3) = a (.wire 812 38) ∧ a (.wire 70 3) = a (.wire 812 40) ∧ a (.virt 13800) = a (.wire 812 41) ∧ a (.wire 70 3) = a (.wire 812 42) ∧ a (.wire 70 3) = a (.wire 812 44) ∧ a (.virt 13801) = a (.wire 812 45) ∧ a (.wire 70 3) = a (.wire 812 46) ∧ a (.wire 70 39) = a (.wire 812 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1564, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1564, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1565 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 13970) = a (.wire 812 49) ∧ a (.wire 70 39) = a (.wire 812 50) ∧ a (.wire 70 39) = a (.wire 812 52) ∧ a (.virt 13971) = a (.wire 812 53) ∧ a (.wire 70 39) = a (.wire 812 54) ∧ a (.wire 70 39) = a (.wire 812 56) ∧ a (.virt 13972) = a (.wire 812 57) ∧ a (.wire 70 39) = a (.wire 812 58) ∧ a (.wire 70 39) = a (.wire 812 60) ∧ a (.virt 13973) = a (.wire 812 61) ∧ a (.wire 70 39) = a (.wire 812 62) ∧ a (.wire 70 39) = a (.wire 812 64) ∧ a (.virt 13974) = a (.wire 812 65) ∧ a (.wire 70 39) = a (.wire 812 66) ∧ a (.wire 70 39) = a (.wire 812 68) ∧ a (.virt 13975) = a (.wire 812 69) ∧ a (.wire 70 39) = a (.wire 812 70) ∧ a (.wire 70 39) = a (.wire 812 72) ∧ a (.virt 13976) = a (.wire 812 73) ∧ a (.wire 70 39) = a (.wire 812 74) ∧ a (.wire 70 39) = a (.wire 812 76) ∧ a (.virt 13977) = a (.wire 812 77) ∧ a (.wire 70 39) = a (.wire 812 78) ∧ a (.wire 70 39) = a (.wire 813 0) ∧ a (.virt 13978) = a (.wire 813 1) ∧ a (.wire 70 39) = a (.wire 813 2) ∧ a (.wire 70 39) = a (.wire 813 4) ∧ a (.virt 13979) = a (.wire 813 5) ∧ a (.wire 70 39) = a (.wire 813 6) ∧ a (.wire 70 39) = a (.wire 813 8) ∧ a (.virt 13980) = a (.wire 813 9) ∧ a (.wire 70 39) = a (.wire 813 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1565, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1565, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1566 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 70 39) = a (.wire 813 12) ∧ a (.virt 13981) = a (.wire 813 13) ∧ a (.wire 70 39) = a (.wire 813 14) ∧ a (.wire 70 39) = a (.wire 813 16) ∧ a (.virt 13982) = a (.wire 813 17) ∧ a (.wire 70 39) = a (.wire 813 18) ∧ a (.wire 70 39) = a (.wire 813 20) ∧ a (.virt 13983) = a (.wire 813 21) ∧ a (.wire 70 39) = a (.wire 813 22) ∧ a (.wire 70 39) = a (.wire 813 24) ∧ a (.virt 13984) = a (.wire 813 25) ∧ a (.wire 70 39) = a (.wire 813 26) ∧ a (.wire 70 39) = a (.wire 813 28) ∧ a (.virt 13985) = a (.wire 813 29) ∧ a (.wire 70 39) = a (.wire 813 30) ∧ a (.wire 70 39) = a (.wire 813 32) ∧ a (.virt 13986) = a (.wire 813 33) ∧ a (.wire 70 39) = a (.wire 813 34) ∧ a (.wire 70 39) = a (.wire 813 36) ∧ a (.virt 13987) = a (.wire 813 37) ∧ a (.wire 70 39) = a (.wire 813 38) ∧ a (.wire 70 39) = a (.wire 813 40) ∧ a (.virt 13988) = a (.wire 813 41) ∧ a (.wire 70 39) = a (.wire 813 42) ∧ a (.wire 70 39) = a (.wire 813 44) ∧ a (.virt 13989) = a (.wire 813 45) ∧ a (.wire 70 39) = a (.wire 813 46) ∧ a (.wire 70 39) = a (.wire 813 48) ∧ a (.virt 13990) = a (.wire 813 49) ∧ a (.wire 70 39) = a (.wire 813 50) ∧ a (.wire 70 39) = a (.wire 813 52) ∧ a (.virt 13991) = a (.wire 813 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1566, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1566, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1567 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 70 39) = a (.wire 813 54) ∧ a (.wire 70 39) = a (.wire 813 56) ∧ a (.virt 13992) = a (.wire 813 57) ∧ a (.wire 70 39) = a (.wire 813 58) ∧ a (.wire 70 39) = a (.wire 813 60) ∧ a (.virt 13993) = a (.wire 813 61) ∧ a (.wire 70 39) = a (.wire 813 62) ∧ a (.wire 70 39) = a (.wire 813 64) ∧ a (.virt 13994) = a (.wire 813 65) ∧ a (.wire 70 39) = a (.wire 813 66) ∧ a (.wire 70 39) = a (.wire 813 68) ∧ a (.virt 13995) = a (.wire 813 69) ∧ a (.wire 70 39) = a (.wire 813 70) ∧ a (.wire 70 39) = a (.wire 813 72) ∧ a (.virt 13996) = a (.wire 813 73) ∧ a (.wire 70 39) = a (.wire 813 74) ∧ a (.wire 70 39) = a (.wire 813 76) ∧ a (.virt 13997) = a (.wire 813 77) ∧ a (.wire 70 39) = a (.wire 813 78) ∧ a (.wire 70 39) = a (.wire 814 0) ∧ a (.virt 13998) = a (.wire 814 1) ∧ a (.wire 70 39) = a (.wire 814 2) ∧ a (.wire 70 39) = a (.wire 814 4) ∧ a (.virt 13999) = a (.wire 814 5) ∧ a (.wire 70 39) = a (.wire 814 6) ∧ a (.wire 70 39) = a (.wire 814 8) ∧ a (.virt 14000) = a (.wire 814 9) ∧ a (.wire 70 39) = a (.wire 814 10) ∧ a (.wire 70 39) = a (.wire 814 12) ∧ a (.virt 14001) = a (.wire 814 13) ∧ a (.wire 70 39) = a (.wire 814 14) ∧ a (.wire 70 75) = a (.wire 814 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1567, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1567, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1568 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 14170) = a (.wire 814 17) ∧ a (.wire 70 75) = a (.wire 814 18) ∧ a (.wire 70 75) = a (.wire 814 20) ∧ a (.virt 14171) = a (.wire 814 21) ∧ a (.wire 70 75) = a (.wire 814 22) ∧ a (.wire 70 75) = a (.wire 814 24) ∧ a (.virt 14172) = a (.wire 814 25) ∧ a (.wire 70 75) = a (.wire 814 26) ∧ a (.wire 70 75) = a (.wire 814 28) ∧ a (.virt 14173) = a (.wire 814 29) ∧ a (.wire 70 75) = a (.wire 814 30) ∧ a (.wire 70 75) = a (.wire 814 32) ∧ a (.virt 14174) = a (.wire 814 33) ∧ a (.wire 70 75) = a (.wire 814 34) ∧ a (.wire 70 75) = a (.wire 814 36) ∧ a (.virt 14175) = a (.wire 814 37) ∧ a (.wire 70 75) = a (.wire 814 38) ∧ a (.wire 70 75) = a (.wire 814 40) ∧ a (.virt 14176) = a (.wire 814 41) ∧ a (.wire 70 75) = a (.wire 814 42) ∧ a (.wire 70 75) = a (.wire 814 44) ∧ a (.virt 14177) = a (.wire 814 45) ∧ a (.wire 70 75) = a (.wire 814 46) ∧ a (.wire 70 75) = a (.wire 814 48) ∧ a (.virt 14178) = a (.wire 814 49) ∧ a (.wire 70 75) = a (.wire 814 50) ∧ a (.wire 70 75) = a (.wire 814 52) ∧ a (.virt 14179) = a (.wire 814 53) ∧ a (.wire 70 75) = a (.wire 814 54) ∧ a (.wire 70 75) = a (.wire 814 56) ∧ a (.virt 14180) = a (.wire 814 57) ∧ a (.wire 70 75) = a (.wire 814 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1568, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1568, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1569 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 70 75) = a (.wire 814 60) ∧ a (.virt 14181) = a (.wire 814 61) ∧ a (.wire 70 75) = a (.wire 814 62) ∧ a (.wire 70 75) = a (.wire 814 64) ∧ a (.virt 14182) = a (.wire 814 65) ∧ a (.wire 70 75) = a (.wire 814 66) ∧ a (.wire 70 75) = a (.wire 814 68) ∧ a (.virt 14183) = a (.wire 814 69) ∧ a (.wire 70 75) = a (.wire 814 70) ∧ a (.wire 70 75) = a (.wire 814 72) ∧ a (.virt 14184) = a (.wire 814 73) ∧ a (.wire 70 75) = a (.wire 814 74) ∧ a (.wire 70 75) = a (.wire 814 76) ∧ a (.virt 14185) = a (.wire 814 77) ∧ a (.wire 70 75) = a (.wire 814 78) ∧ a (.wire 70 75) = a (.wire 815 0) ∧ a (.virt 14186) = a (.wire 815 1) ∧ a (.wire 70 75) = a (.wire 815 2) ∧ a (.wire 70 75) = a (.wire 815 4) ∧ a (.virt 14187) = a (.wire 815 5) ∧ a (.wire 70 75) = a (.wire 815 6) ∧ a (.wire 70 75) = a (.wire 815 8) ∧ a (.virt 14188) = a (.wire 815 9) ∧ a (.wire 70 75) = a (.wire 815 10) ∧ a (.wire 70 75) = a (.wire 815 12) ∧ a (.virt 14189) = a (.wire 815 13) ∧ a (.wire 70 75) = a (.wire 815 14) ∧ a (.wire 70 75) = a (.wire 815 16) ∧ a (.virt 14190) = a (.wire 815 17) ∧ a (.wire 70 75) = a (.wire 815 18) ∧ a (.wire 70 75) = a (.wire 815 20) ∧ a (.virt 14191) = a (.wire 815 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1569, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1569, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1570 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 70 75) = a (.wire 815 22) ∧ a (.wire 70 75) = a (.wire 815 24) ∧ a (.virt 14192) = a (.wire 815 25) ∧ a (.wire 70 75) = a (.wire 815 26) ∧ a (.wire 70 75) = a (.wire 815 28) ∧ a (.virt 14193) = a (.wire 815 29) ∧ a (.wire 70 75) = a (.wire 815 30) ∧ a (.wire 70 75) = a (.wire 815 32) ∧ a (.virt 14194) = a (.wire 815 33) ∧ a (.wire 70 75) = a (.wire 815 34) ∧ a (.wire 70 75) = a (.wire 815 36) ∧ a (.virt 14195) = a (.wire 815 37) ∧ a (.wire 70 75) = a (.wire 815 38) ∧ a (.wire 70 75) = a (.wire 815 40) ∧ a (.virt 14196) = a (.wire 815 41) ∧ a (.wire 70 75) = a (.wire 815 42) ∧ a (.wire 70 75) = a (.wire 815 44) ∧ a (.virt 14197) = a (.wire 815 45) ∧ a (.wire 70 75) = a (.wire 815 46) ∧ a (.wire 70 75) = a (.wire 815 48) ∧ a (.virt 14198) = a (.wire 815 49) ∧ a (.wire 70 75) = a (.wire 815 50) ∧ a (.wire 70 75) = a (.wire 815 52) ∧ a (.virt 14199) = a (.wire 815 53) ∧ a (.wire 70 75) = a (.wire 815 54) ∧ a (.wire 70 75) = a (.wire 815 56) ∧ a (.virt 14200) = a (.wire 815 57) ∧ a (.wire 70 75) = a (.wire 815 58) ∧ a (.wire 70 75) = a (.wire 815 60) ∧ a (.virt 14201) = a (.wire 815 61) ∧ a (.wire 70 75) = a (.wire 815 62) ∧ a (.wire 72 31) = a (.wire 815 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1570, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1570, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1571 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 14370) = a (.wire 815 65) ∧ a (.wire 72 31) = a (.wire 815 66) ∧ a (.wire 72 31) = a (.wire 815 68) ∧ a (.virt 14371) = a (.wire 815 69) ∧ a (.wire 72 31) = a (.wire 815 70) ∧ a (.wire 72 31) = a (.wire 815 72) ∧ a (.virt 14372) = a (.wire 815 73) ∧ a (.wire 72 31) = a (.wire 815 74) ∧ a (.wire 72 31) = a (.wire 815 76) ∧ a (.virt 14373) = a (.wire 815 77) ∧ a (.wire 72 31) = a (.wire 815 78) ∧ a (.wire 72 31) = a (.wire 816 0) ∧ a (.virt 14374) = a (.wire 816 1) ∧ a (.wire 72 31) = a (.wire 816 2) ∧ a (.wire 72 31) = a (.wire 816 4) ∧ a (.virt 14375) = a (.wire 816 5) ∧ a (.wire 72 31) = a (.wire 816 6) ∧ a (.wire 72 31) = a (.wire 816 8) ∧ a (.virt 14376) = a (.wire 816 9) ∧ a (.wire 72 31) = a (.wire 816 10) ∧ a (.wire 72 31) = a (.wire 816 12) ∧ a (.virt 14377) = a (.wire 816 13) ∧ a (.wire 72 31) = a (.wire 816 14) ∧ a (.wire 72 31) = a (.wire 816 16) ∧ a (.virt 14378) = a (.wire 816 17) ∧ a (.wire 72 31) = a (.wire 816 18) ∧ a (.wire 72 31) = a (.wire 816 20) ∧ a (.virt 14379) = a (.wire 816 21) ∧ a (.wire 72 31) = a (.wire 816 22) ∧ a (.wire 72 31) = a (.wire 816 24) ∧ a (.virt 14380) = a (.wire 816 25) ∧ a (.wire 72 31) = a (.wire 816 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1571, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1571, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1572 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 72 31) = a (.wire 816 28) ∧ a (.virt 14381) = a (.wire 816 29) ∧ a (.wire 72 31) = a (.wire 816 30) ∧ a (.wire 72 31) = a (.wire 816 32) ∧ a (.virt 14382) = a (.wire 816 33) ∧ a (.wire 72 31) = a (.wire 816 34) ∧ a (.wire 72 31) = a (.wire 816 36) ∧ a (.virt 14383) = a (.wire 816 37) ∧ a (.wire 72 31) = a (.wire 816 38) ∧ a (.wire 72 31) = a (.wire 816 40) ∧ a (.virt 14384) = a (.wire 816 41) ∧ a (.wire 72 31) = a (.wire 816 42) ∧ a (.wire 72 31) = a (.wire 816 44) ∧ a (.virt 14385) = a (.wire 816 45) ∧ a (.wire 72 31) = a (.wire 816 46) ∧ a (.wire 72 31) = a (.wire 816 48) ∧ a (.virt 14386) = a (.wire 816 49) ∧ a (.wire 72 31) = a (.wire 816 50) ∧ a (.wire 72 31) = a (.wire 816 52) ∧ a (.virt 14387) = a (.wire 816 53) ∧ a (.wire 72 31) = a (.wire 816 54) ∧ a (.wire 72 31) = a (.wire 816 56) ∧ a (.virt 14388) = a (.wire 816 57) ∧ a (.wire 72 31) = a (.wire 816 58) ∧ a (.wire 72 31) = a (.wire 816 60) ∧ a (.virt 14389) = a (.wire 816 61) ∧ a (.wire 72 31) = a (.wire 816 62) ∧ a (.wire 72 31) = a (.wire 816 64) ∧ a (.virt 14390) = a (.wire 816 65) ∧ a (.wire 72 31) = a (.wire 816 66) ∧ a (.wire 72 31) = a (.wire 816 68) ∧ a (.virt 14391) = a (.wire 816 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1572, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1572, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1573 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 72 31) = a (.wire 816 70) ∧ a (.wire 72 31) = a (.wire 816 72) ∧ a (.virt 14392) = a (.wire 816 73) ∧ a (.wire 72 31) = a (.wire 816 74) ∧ a (.wire 72 31) = a (.wire 816 76) ∧ a (.virt 14393) = a (.wire 816 77) ∧ a (.wire 72 31) = a (.wire 816 78) ∧ a (.wire 72 31) = a (.wire 817 0) ∧ a (.virt 14394) = a (.wire 817 1) ∧ a (.wire 72 31) = a (.wire 817 2) ∧ a (.wire 72 31) = a (.wire 817 4) ∧ a (.virt 14395) = a (.wire 817 5) ∧ a (.wire 72 31) = a (.wire 817 6) ∧ a (.wire 72 31) = a (.wire 817 8) ∧ a (.virt 14396) = a (.wire 817 9) ∧ a (.wire 72 31) = a (.wire 817 10) ∧ a (.wire 72 31) = a (.wire 817 12) ∧ a (.virt 14397) = a (.wire 817 13) ∧ a (.wire 72 31) = a (.wire 817 14) ∧ a (.wire 72 31) = a (.wire 817 16) ∧ a (.virt 14398) = a (.wire 817 17) ∧ a (.wire 72 31) = a (.wire 817 18) ∧ a (.wire 72 31) = a (.wire 817 20) ∧ a (.virt 14399) = a (.wire 817 21) ∧ a (.wire 72 31) = a (.wire 817 22) ∧ a (.wire 72 31) = a (.wire 817 24) ∧ a (.virt 14400) = a (.wire 817 25) ∧ a (.wire 72 31) = a (.wire 817 26) ∧ a (.wire 72 31) = a (.wire 817 28) ∧ a (.virt 14401) = a (.wire 817 29) ∧ a (.wire 72 31) = a (.wire 817 30) ∧ a (.wire 72 67) = a (.wire 817 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1573, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1573, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1574 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 14570) = a (.wire 817 33) ∧ a (.wire 72 67) = a (.wire 817 34) ∧ a (.wire 72 67) = a (.wire 817 36) ∧ a (.virt 14571) = a (.wire 817 37) ∧ a (.wire 72 67) = a (.wire 817 38) ∧ a (.wire 72 67) = a (.wire 817 40) ∧ a (.virt 14572) = a (.wire 817 41) ∧ a (.wire 72 67) = a (.wire 817 42) ∧ a (.wire 72 67) = a (.wire 817 44) ∧ a (.virt 14573) = a (.wire 817 45) ∧ a (.wire 72 67) = a (.wire 817 46) ∧ a (.wire 72 67) = a (.wire 817 48) ∧ a (.virt 14574) = a (.wire 817 49) ∧ a (.wire 72 67) = a (.wire 817 50) ∧ a (.wire 72 67) = a (.wire 817 52) ∧ a (.virt 14575) = a (.wire 817 53) ∧ a (.wire 72 67) = a (.wire 817 54) ∧ a (.wire 72 67) = a (.wire 817 56) ∧ a (.virt 14576) = a (.wire 817 57) ∧ a (.wire 72 67) = a (.wire 817 58) ∧ a (.wire 72 67) = a (.wire 817 60) ∧ a (.virt 14577) = a (.wire 817 61) ∧ a (.wire 72 67) = a (.wire 817 62) ∧ a (.wire 72 67) = a (.wire 817 64) ∧ a (.virt 14578) = a (.wire 817 65) ∧ a (.wire 72 67) = a (.wire 817 66) ∧ a (.wire 72 67) = a (.wire 817 68) ∧ a (.virt 14579) = a (.wire 817 69) ∧ a (.wire 72 67) = a (.wire 817 70) ∧ a (.wire 72 67) = a (.wire 817 72) ∧ a (.virt 14580) = a (.wire 817 73) ∧ a (.wire 72 67) = a (.wire 817 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1574, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1574, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1575 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 72 67) = a (.wire 817 76) ∧ a (.virt 14581) = a (.wire 817 77) ∧ a (.wire 72 67) = a (.wire 817 78) ∧ a (.wire 72 67) = a (.wire 818 0) ∧ a (.virt 14582) = a (.wire 818 1) ∧ a (.wire 72 67) = a (.wire 818 2) ∧ a (.wire 72 67) = a (.wire 818 4) ∧ a (.virt 14583) = a (.wire 818 5) ∧ a (.wire 72 67) = a (.wire 818 6) ∧ a (.wire 72 67) = a (.wire 818 8) ∧ a (.virt 14584) = a (.wire 818 9) ∧ a (.wire 72 67) = a (.wire 818 10) ∧ a (.wire 72 67) = a (.wire 818 12) ∧ a (.virt 14585) = a (.wire 818 13) ∧ a (.wire 72 67) = a (.wire 818 14) ∧ a (.wire 72 67) = a (.wire 818 16) ∧ a (.virt 14586) = a (.wire 818 17) ∧ a (.wire 72 67) = a (.wire 818 18) ∧ a (.wire 72 67) = a (.wire 818 20) ∧ a (.virt 14587) = a (.wire 818 21) ∧ a (.wire 72 67) = a (.wire 818 22) ∧ a (.wire 72 67) = a (.wire 818 24) ∧ a (.virt 14588) = a (.wire 818 25) ∧ a (.wire 72 67) = a (.wire 818 26) ∧ a (.wire 72 67) = a (.wire 818 28) ∧ a (.virt 14589) = a (.wire 818 29) ∧ a (.wire 72 67) = a (.wire 818 30) ∧ a (.wire 72 67) = a (.wire 818 32) ∧ a (.virt 14590) = a (.wire 818 33) ∧ a (.wire 72 67) = a (.wire 818 34) ∧ a (.wire 72 67) = a (.wire 818 36) ∧ a (.virt 14591) = a (.wire 818 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1575, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1575, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1576 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 72 67) = a (.wire 818 38) ∧ a (.wire 72 67) = a (.wire 818 40) ∧ a (.virt 14592) = a (.wire 818 41) ∧ a (.wire 72 67) = a (.wire 818 42) ∧ a (.wire 72 67) = a (.wire 818 44) ∧ a (.virt 14593) = a (.wire 818 45) ∧ a (.wire 72 67) = a (.wire 818 46) ∧ a (.wire 72 67) = a (.wire 818 48) ∧ a (.virt 14594) = a (.wire 818 49) ∧ a (.wire 72 67) = a (.wire 818 50) ∧ a (.wire 72 67) = a (.wire 818 52) ∧ a (.virt 14595) = a (.wire 818 53) ∧ a (.wire 72 67) = a (.wire 818 54) ∧ a (.wire 72 67) = a (.wire 818 56) ∧ a (.virt 14596) = a (.wire 818 57) ∧ a (.wire 72 67) = a (.wire 818 58) ∧ a (.wire 72 67) = a (.wire 818 60) ∧ a (.virt 14597) = a (.wire 818 61) ∧ a (.wire 72 67) = a (.wire 818 62) ∧ a (.wire 72 67) = a (.wire 818 64) ∧ a (.virt 14598) = a (.wire 818 65) ∧ a (.wire 72 67) = a (.wire 818 66) ∧ a (.wire 72 67) = a (.wire 818 68) ∧ a (.virt 14599) = a (.wire 818 69) ∧ a (.wire 72 67) = a (.wire 818 70) ∧ a (.wire 72 67) = a (.wire 818 72) ∧ a (.virt 14600) = a (.wire 818 73) ∧ a (.wire 72 67) = a (.wire 818 74) ∧ a (.wire 72 67) = a (.wire 818 76) ∧ a (.virt 14601) = a (.wire 818 77) ∧ a (.wire 72 67) = a (.wire 818 78) ∧ a (.wire 75 23) = a (.wire 819 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1576, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1576, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1577 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 14770) = a (.wire 819 1) ∧ a (.wire 75 23) = a (.wire 819 2) ∧ a (.wire 75 23) = a (.wire 819 4) ∧ a (.virt 14771) = a (.wire 819 5) ∧ a (.wire 75 23) = a (.wire 819 6) ∧ a (.wire 75 23) = a (.wire 819 8) ∧ a (.virt 14772) = a (.wire 819 9) ∧ a (.wire 75 23) = a (.wire 819 10) ∧ a (.wire 75 23) = a (.wire 819 12) ∧ a (.virt 14773) = a (.wire 819 13) ∧ a (.wire 75 23) = a (.wire 819 14) ∧ a (.wire 75 23) = a (.wire 819 16) ∧ a (.virt 14774) = a (.wire 819 17) ∧ a (.wire 75 23) = a (.wire 819 18) ∧ a (.wire 75 23) = a (.wire 819 20) ∧ a (.virt 14775) = a (.wire 819 21) ∧ a (.wire 75 23) = a (.wire 819 22) ∧ a (.wire 75 23) = a (.wire 819 24) ∧ a (.virt 14776) = a (.wire 819 25) ∧ a (.wire 75 23) = a (.wire 819 26) ∧ a (.wire 75 23) = a (.wire 819 28) ∧ a (.virt 14777) = a (.wire 819 29) ∧ a (.wire 75 23) = a (.wire 819 30) ∧ a (.wire 75 23) = a (.wire 819 32) ∧ a (.virt 14778) = a (.wire 819 33) ∧ a (.wire 75 23) = a (.wire 819 34) ∧ a (.wire 75 23) = a (.wire 819 36) ∧ a (.virt 14779) = a (.wire 819 37) ∧ a (.wire 75 23) = a (.wire 819 38) ∧ a (.wire 75 23) = a (.wire 819 40) ∧ a (.virt 14780) = a (.wire 819 41) ∧ a (.wire 75 23) = a (.wire 819 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1577, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1577, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1578 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 75 23) = a (.wire 819 44) ∧ a (.virt 14781) = a (.wire 819 45) ∧ a (.wire 75 23) = a (.wire 819 46) ∧ a (.wire 75 23) = a (.wire 819 48) ∧ a (.virt 14782) = a (.wire 819 49) ∧ a (.wire 75 23) = a (.wire 819 50) ∧ a (.wire 75 23) = a (.wire 819 52) ∧ a (.virt 14783) = a (.wire 819 53) ∧ a (.wire 75 23) = a (.wire 819 54) ∧ a (.wire 75 23) = a (.wire 819 56) ∧ a (.virt 14784) = a (.wire 819 57) ∧ a (.wire 75 23) = a (.wire 819 58) ∧ a (.wire 75 23) = a (.wire 819 60) ∧ a (.virt 14785) = a (.wire 819 61) ∧ a (.wire 75 23) = a (.wire 819 62) ∧ a (.wire 75 23) = a (.wire 819 64) ∧ a (.virt 14786) = a (.wire 819 65) ∧ a (.wire 75 23) = a (.wire 819 66) ∧ a (.wire 75 23) = a (.wire 819 68) ∧ a (.virt 14787) = a (.wire 819 69) ∧ a (.wire 75 23) = a (.wire 819 70) ∧ a (.wire 75 23) = a (.wire 819 72) ∧ a (.virt 14788) = a (.wire 819 73) ∧ a (.wire 75 23) = a (.wire 819 74) ∧ a (.wire 75 23) = a (.wire 819 76) ∧ a (.virt 14789) = a (.wire 819 77) ∧ a (.wire 75 23) = a (.wire 819 78) ∧ a (.wire 75 23) = a (.wire 820 0) ∧ a (.virt 14790) = a (.wire 820 1) ∧ a (.wire 75 23) = a (.wire 820 2) ∧ a (.wire 75 23) = a (.wire 820 4) ∧ a (.virt 14791) = a (.wire 820 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1578, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1578, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1579 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 75 23) = a (.wire 820 6) ∧ a (.wire 75 23) = a (.wire 820 8) ∧ a (.virt 14792) = a (.wire 820 9) ∧ a (.wire 75 23) = a (.wire 820 10) ∧ a (.wire 75 23) = a (.wire 820 12) ∧ a (.virt 14793) = a (.wire 820 13) ∧ a (.wire 75 23) = a (.wire 820 14) ∧ a (.wire 75 23) = a (.wire 820 16) ∧ a (.virt 14794) = a (.wire 820 17) ∧ a (.wire 75 23) = a (.wire 820 18) ∧ a (.wire 75 23) = a (.wire 820 20) ∧ a (.virt 14795) = a (.wire 820 21) ∧ a (.wire 75 23) = a (.wire 820 22) ∧ a (.wire 75 23) = a (.wire 820 24) ∧ a (.virt 14796) = a (.wire 820 25) ∧ a (.wire 75 23) = a (.wire 820 26) ∧ a (.wire 75 23) = a (.wire 820 28) ∧ a (.virt 14797) = a (.wire 820 29) ∧ a (.wire 75 23) = a (.wire 820 30) ∧ a (.wire 75 23) = a (.wire 820 32) ∧ a (.virt 14798) = a (.wire 820 33) ∧ a (.wire 75 23) = a (.wire 820 34) ∧ a (.wire 75 23) = a (.wire 820 36) ∧ a (.virt 14799) = a (.wire 820 37) ∧ a (.wire 75 23) = a (.wire 820 38) ∧ a (.wire 75 23) = a (.wire 820 40) ∧ a (.virt 14800) = a (.wire 820 41) ∧ a (.wire 75 23) = a (.wire 820 42) ∧ a (.wire 75 23) = a (.wire 820 44) ∧ a (.virt 14801) = a (.wire 820 45) ∧ a (.wire 75 23) = a (.wire 820 46) ∧ a (.wire 75 59) = a (.wire 820 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1579, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1579, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1580 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 14970) = a (.wire 820 49) ∧ a (.wire 75 59) = a (.wire 820 50) ∧ a (.wire 75 59) = a (.wire 820 52) ∧ a (.virt 14971) = a (.wire 820 53) ∧ a (.wire 75 59) = a (.wire 820 54) ∧ a (.wire 75 59) = a (.wire 820 56) ∧ a (.virt 14972) = a (.wire 820 57) ∧ a (.wire 75 59) = a (.wire 820 58) ∧ a (.wire 75 59) = a (.wire 820 60) ∧ a (.virt 14973) = a (.wire 820 61) ∧ a (.wire 75 59) = a (.wire 820 62) ∧ a (.wire 75 59) = a (.wire 820 64) ∧ a (.virt 14974) = a (.wire 820 65) ∧ a (.wire 75 59) = a (.wire 820 66) ∧ a (.wire 75 59) = a (.wire 820 68) ∧ a (.virt 14975) = a (.wire 820 69) ∧ a (.wire 75 59) = a (.wire 820 70) ∧ a (.wire 75 59) = a (.wire 820 72) ∧ a (.virt 14976) = a (.wire 820 73) ∧ a (.wire 75 59) = a (.wire 820 74) ∧ a (.wire 75 59) = a (.wire 820 76) ∧ a (.virt 14977) = a (.wire 820 77) ∧ a (.wire 75 59) = a (.wire 820 78) ∧ a (.wire 75 59) = a (.wire 821 0) ∧ a (.virt 14978) = a (.wire 821 1) ∧ a (.wire 75 59) = a (.wire 821 2) ∧ a (.wire 75 59) = a (.wire 821 4) ∧ a (.virt 14979) = a (.wire 821 5) ∧ a (.wire 75 59) = a (.wire 821 6) ∧ a (.wire 75 59) = a (.wire 821 8) ∧ a (.virt 14980) = a (.wire 821 9) ∧ a (.wire 75 59) = a (.wire 821 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1580, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1580, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1581 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 75 59) = a (.wire 821 12) ∧ a (.virt 14981) = a (.wire 821 13) ∧ a (.wire 75 59) = a (.wire 821 14) ∧ a (.wire 75 59) = a (.wire 821 16) ∧ a (.virt 14982) = a (.wire 821 17) ∧ a (.wire 75 59) = a (.wire 821 18) ∧ a (.wire 75 59) = a (.wire 821 20) ∧ a (.virt 14983) = a (.wire 821 21) ∧ a (.wire 75 59) = a (.wire 821 22) ∧ a (.wire 75 59) = a (.wire 821 24) ∧ a (.virt 14984) = a (.wire 821 25) ∧ a (.wire 75 59) = a (.wire 821 26) ∧ a (.wire 75 59) = a (.wire 821 28) ∧ a (.virt 14985) = a (.wire 821 29) ∧ a (.wire 75 59) = a (.wire 821 30) ∧ a (.wire 75 59) = a (.wire 821 32) ∧ a (.virt 14986) = a (.wire 821 33) ∧ a (.wire 75 59) = a (.wire 821 34) ∧ a (.wire 75 59) = a (.wire 821 36) ∧ a (.virt 14987) = a (.wire 821 37) ∧ a (.wire 75 59) = a (.wire 821 38) ∧ a (.wire 75 59) = a (.wire 821 40) ∧ a (.virt 14988) = a (.wire 821 41) ∧ a (.wire 75 59) = a (.wire 821 42) ∧ a (.wire 75 59) = a (.wire 821 44) ∧ a (.virt 14989) = a (.wire 821 45) ∧ a (.wire 75 59) = a (.wire 821 46) ∧ a (.wire 75 59) = a (.wire 821 48) ∧ a (.virt 14990) = a (.wire 821 49) ∧ a (.wire 75 59) = a (.wire 821 50) ∧ a (.wire 75 59) = a (.wire 821 52) ∧ a (.virt 14991) = a (.wire 821 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1581, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1581, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1582 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 75 59) = a (.wire 821 54) ∧ a (.wire 75 59) = a (.wire 821 56) ∧ a (.virt 14992) = a (.wire 821 57) ∧ a (.wire 75 59) = a (.wire 821 58) ∧ a (.wire 75 59) = a (.wire 821 60) ∧ a (.virt 14993) = a (.wire 821 61) ∧ a (.wire 75 59) = a (.wire 821 62) ∧ a (.wire 75 59) = a (.wire 821 64) ∧ a (.virt 14994) = a (.wire 821 65) ∧ a (.wire 75 59) = a (.wire 821 66) ∧ a (.wire 75 59) = a (.wire 821 68) ∧ a (.virt 14995) = a (.wire 821 69) ∧ a (.wire 75 59) = a (.wire 821 70) ∧ a (.wire 75 59) = a (.wire 821 72) ∧ a (.virt 14996) = a (.wire 821 73) ∧ a (.wire 75 59) = a (.wire 821 74) ∧ a (.wire 75 59) = a (.wire 821 76) ∧ a (.virt 14997) = a (.wire 821 77) ∧ a (.wire 75 59) = a (.wire 821 78) ∧ a (.wire 75 59) = a (.wire 822 0) ∧ a (.virt 14998) = a (.wire 822 1) ∧ a (.wire 75 59) = a (.wire 822 2) ∧ a (.wire 75 59) = a (.wire 822 4) ∧ a (.virt 14999) = a (.wire 822 5) ∧ a (.wire 75 59) = a (.wire 822 6) ∧ a (.wire 75 59) = a (.wire 822 8) ∧ a (.virt 15000) = a (.wire 822 9) ∧ a (.wire 75 59) = a (.wire 822 10) ∧ a (.wire 75 59) = a (.wire 822 12) ∧ a (.virt 15001) = a (.wire 822 13) ∧ a (.wire 75 59) = a (.wire 822 14) ∧ a (.wire 77 15) = a (.wire 822 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1582, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1582, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1583 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 15170) = a (.wire 822 17) ∧ a (.wire 77 15) = a (.wire 822 18) ∧ a (.wire 77 15) = a (.wire 822 20) ∧ a (.virt 15171) = a (.wire 822 21) ∧ a (.wire 77 15) = a (.wire 822 22) ∧ a (.wire 77 15) = a (.wire 822 24) ∧ a (.virt 15172) = a (.wire 822 25) ∧ a (.wire 77 15) = a (.wire 822 26) ∧ a (.wire 77 15) = a (.wire 822 28) ∧ a (.virt 15173) = a (.wire 822 29) ∧ a (.wire 77 15) = a (.wire 822 30) ∧ a (.wire 77 15) = a (.wire 822 32) ∧ a (.virt 15174) = a (.wire 822 33) ∧ a (.wire 77 15) = a (.wire 822 34) ∧ a (.wire 77 15) = a (.wire 822 36) ∧ a (.virt 15175) = a (.wire 822 37) ∧ a (.wire 77 15) = a (.wire 822 38) ∧ a (.wire 77 15) = a (.wire 822 40) ∧ a (.virt 15176) = a (.wire 822 41) ∧ a (.wire 77 15) = a (.wire 822 42) ∧ a (.wire 77 15) = a (.wire 822 44) ∧ a (.virt 15177) = a (.wire 822 45) ∧ a (.wire 77 15) = a (.wire 822 46) ∧ a (.wire 77 15) = a (.wire 822 48) ∧ a (.virt 15178) = a (.wire 822 49) ∧ a (.wire 77 15) = a (.wire 822 50) ∧ a (.wire 77 15) = a (.wire 822 52) ∧ a (.virt 15179) = a (.wire 822 53) ∧ a (.wire 77 15) = a (.wire 822 54) ∧ a (.wire 77 15) = a (.wire 822 56) ∧ a (.virt 15180) = a (.wire 822 57) ∧ a (.wire 77 15) = a (.wire 822 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1583, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1583, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1584 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 77 15) = a (.wire 822 60) ∧ a (.virt 15181) = a (.wire 822 61) ∧ a (.wire 77 15) = a (.wire 822 62) ∧ a (.wire 77 15) = a (.wire 822 64) ∧ a (.virt 15182) = a (.wire 822 65) ∧ a (.wire 77 15) = a (.wire 822 66) ∧ a (.wire 77 15) = a (.wire 822 68) ∧ a (.virt 15183) = a (.wire 822 69) ∧ a (.wire 77 15) = a (.wire 822 70) ∧ a (.wire 77 15) = a (.wire 822 72) ∧ a (.virt 15184) = a (.wire 822 73) ∧ a (.wire 77 15) = a (.wire 822 74) ∧ a (.wire 77 15) = a (.wire 822 76) ∧ a (.virt 15185) = a (.wire 822 77) ∧ a (.wire 77 15) = a (.wire 822 78) ∧ a (.wire 77 15) = a (.wire 823 0) ∧ a (.virt 15186) = a (.wire 823 1) ∧ a (.wire 77 15) = a (.wire 823 2) ∧ a (.wire 77 15) = a (.wire 823 4) ∧ a (.virt 15187) = a (.wire 823 5) ∧ a (.wire 77 15) = a (.wire 823 6) ∧ a (.wire 77 15) = a (.wire 823 8) ∧ a (.virt 15188) = a (.wire 823 9) ∧ a (.wire 77 15) = a (.wire 823 10) ∧ a (.wire 77 15) = a (.wire 823 12) ∧ a (.virt 15189) = a (.wire 823 13) ∧ a (.wire 77 15) = a (.wire 823 14) ∧ a (.wire 77 15) = a (.wire 823 16) ∧ a (.virt 15190) = a (.wire 823 17) ∧ a (.wire 77 15) = a (.wire 823 18) ∧ a (.wire 77 15) = a (.wire 823 20) ∧ a (.virt 15191) = a (.wire 823 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1584, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1584, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1585 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 77 15) = a (.wire 823 22) ∧ a (.wire 77 15) = a (.wire 823 24) ∧ a (.virt 15192) = a (.wire 823 25) ∧ a (.wire 77 15) = a (.wire 823 26) ∧ a (.wire 77 15) = a (.wire 823 28) ∧ a (.virt 15193) = a (.wire 823 29) ∧ a (.wire 77 15) = a (.wire 823 30) ∧ a (.wire 77 15) = a (.wire 823 32) ∧ a (.virt 15194) = a (.wire 823 33) ∧ a (.wire 77 15) = a (.wire 823 34) ∧ a (.wire 77 15) = a (.wire 823 36) ∧ a (.virt 15195) = a (.wire 823 37) ∧ a (.wire 77 15) = a (.wire 823 38) ∧ a (.wire 77 15) = a (.wire 823 40) ∧ a (.virt 15196) = a (.wire 823 41) ∧ a (.wire 77 15) = a (.wire 823 42) ∧ a (.wire 77 15) = a (.wire 823 44) ∧ a (.virt 15197) = a (.wire 823 45) ∧ a (.wire 77 15) = a (.wire 823 46) ∧ a (.wire 77 15) = a (.wire 823 48) ∧ a (.virt 15198) = a (.wire 823 49) ∧ a (.wire 77 15) = a (.wire 823 50) ∧ a (.wire 77 15) = a (.wire 823 52) ∧ a (.virt 15199) = a (.wire 823 53) ∧ a (.wire 77 15) = a (.wire 823 54) ∧ a (.wire 77 15) = a (.wire 823 56) ∧ a (.virt 15200) = a (.wire 823 57) ∧ a (.wire 77 15) = a (.wire 823 58) ∧ a (.wire 77 15) = a (.wire 823 60) ∧ a (.virt 15201) = a (.wire 823 61) ∧ a (.wire 77 15) = a (.wire 823 62) ∧ a (.wire 77 51) = a (.wire 823 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1585, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1585, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1586 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 15370) = a (.wire 823 65) ∧ a (.wire 77 51) = a (.wire 823 66) ∧ a (.wire 77 51) = a (.wire 823 68) ∧ a (.virt 15371) = a (.wire 823 69) ∧ a (.wire 77 51) = a (.wire 823 70) ∧ a (.wire 77 51) = a (.wire 823 72) ∧ a (.virt 15372) = a (.wire 823 73) ∧ a (.wire 77 51) = a (.wire 823 74) ∧ a (.wire 77 51) = a (.wire 823 76) ∧ a (.virt 15373) = a (.wire 823 77) ∧ a (.wire 77 51) = a (.wire 823 78) ∧ a (.wire 77 51) = a (.wire 824 0) ∧ a (.virt 15374) = a (.wire 824 1) ∧ a (.wire 77 51) = a (.wire 824 2) ∧ a (.wire 77 51) = a (.wire 824 4) ∧ a (.virt 15375) = a (.wire 824 5) ∧ a (.wire 77 51) = a (.wire 824 6) ∧ a (.wire 77 51) = a (.wire 824 8) ∧ a (.virt 15376) = a (.wire 824 9) ∧ a (.wire 77 51) = a (.wire 824 10) ∧ a (.wire 77 51) = a (.wire 824 12) ∧ a (.virt 15377) = a (.wire 824 13) ∧ a (.wire 77 51) = a (.wire 824 14) ∧ a (.wire 77 51) = a (.wire 824 16) ∧ a (.virt 15378) = a (.wire 824 17) ∧ a (.wire 77 51) = a (.wire 824 18) ∧ a (.wire 77 51) = a (.wire 824 20) ∧ a (.virt 15379) = a (.wire 824 21) ∧ a (.wire 77 51) = a (.wire 824 22) ∧ a (.wire 77 51) = a (.wire 824 24) ∧ a (.virt 15380) = a (.wire 824 25) ∧ a (.wire 77 51) = a (.wire 824 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1586, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1586, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1587 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 77 51) = a (.wire 824 28) ∧ a (.virt 15381) = a (.wire 824 29) ∧ a (.wire 77 51) = a (.wire 824 30) ∧ a (.wire 77 51) = a (.wire 824 32) ∧ a (.virt 15382) = a (.wire 824 33) ∧ a (.wire 77 51) = a (.wire 824 34) ∧ a (.wire 77 51) = a (.wire 824 36) ∧ a (.virt 15383) = a (.wire 824 37) ∧ a (.wire 77 51) = a (.wire 824 38) ∧ a (.wire 77 51) = a (.wire 824 40) ∧ a (.virt 15384) = a (.wire 824 41) ∧ a (.wire 77 51) = a (.wire 824 42) ∧ a (.wire 77 51) = a (.wire 824 44) ∧ a (.virt 15385) = a (.wire 824 45) ∧ a (.wire 77 51) = a (.wire 824 46) ∧ a (.wire 77 51) = a (.wire 824 48) ∧ a (.virt 15386) = a (.wire 824 49) ∧ a (.wire 77 51) = a (.wire 824 50) ∧ a (.wire 77 51) = a (.wire 824 52) ∧ a (.virt 15387) = a (.wire 824 53) ∧ a (.wire 77 51) = a (.wire 824 54) ∧ a (.wire 77 51) = a (.wire 824 56) ∧ a (.virt 15388) = a (.wire 824 57) ∧ a (.wire 77 51) = a (.wire 824 58) ∧ a (.wire 77 51) = a (.wire 824 60) ∧ a (.virt 15389) = a (.wire 824 61) ∧ a (.wire 77 51) = a (.wire 824 62) ∧ a (.wire 77 51) = a (.wire 824 64) ∧ a (.virt 15390) = a (.wire 824 65) ∧ a (.wire 77 51) = a (.wire 824 66) ∧ a (.wire 77 51) = a (.wire 824 68) ∧ a (.virt 15391) = a (.wire 824 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1587, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1587, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1588 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 77 51) = a (.wire 824 70) ∧ a (.wire 77 51) = a (.wire 824 72) ∧ a (.virt 15392) = a (.wire 824 73) ∧ a (.wire 77 51) = a (.wire 824 74) ∧ a (.wire 77 51) = a (.wire 824 76) ∧ a (.virt 15393) = a (.wire 824 77) ∧ a (.wire 77 51) = a (.wire 824 78) ∧ a (.wire 77 51) = a (.wire 825 0) ∧ a (.virt 15394) = a (.wire 825 1) ∧ a (.wire 77 51) = a (.wire 825 2) ∧ a (.wire 77 51) = a (.wire 825 4) ∧ a (.virt 15395) = a (.wire 825 5) ∧ a (.wire 77 51) = a (.wire 825 6) ∧ a (.wire 77 51) = a (.wire 825 8) ∧ a (.virt 15396) = a (.wire 825 9) ∧ a (.wire 77 51) = a (.wire 825 10) ∧ a (.wire 77 51) = a (.wire 825 12) ∧ a (.virt 15397) = a (.wire 825 13) ∧ a (.wire 77 51) = a (.wire 825 14) ∧ a (.wire 77 51) = a (.wire 825 16) ∧ a (.virt 15398) = a (.wire 825 17) ∧ a (.wire 77 51) = a (.wire 825 18) ∧ a (.wire 77 51) = a (.wire 825 20) ∧ a (.virt 15399) = a (.wire 825 21) ∧ a (.wire 77 51) = a (.wire 825 22) ∧ a (.wire 77 51) = a (.wire 825 24) ∧ a (.virt 15400) = a (.wire 825 25) ∧ a (.wire 77 51) = a (.wire 825 26) ∧ a (.wire 77 51) = a (.wire 825 28) ∧ a (.virt 15401) = a (.wire 825 29) ∧ a (.wire 77 51) = a (.wire 825 30) ∧ a (.wire 79 7) = a (.wire 825 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1588, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1588, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1589 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 15570) = a (.wire 825 33) ∧ a (.wire 79 7) = a (.wire 825 34) ∧ a (.wire 79 7) = a (.wire 825 36) ∧ a (.virt 15571) = a (.wire 825 37) ∧ a (.wire 79 7) = a (.wire 825 38) ∧ a (.wire 79 7) = a (.wire 825 40) ∧ a (.virt 15572) = a (.wire 825 41) ∧ a (.wire 79 7) = a (.wire 825 42) ∧ a (.wire 79 7) = a (.wire 825 44) ∧ a (.virt 15573) = a (.wire 825 45) ∧ a (.wire 79 7) = a (.wire 825 46) ∧ a (.wire 79 7) = a (.wire 825 48) ∧ a (.virt 15574) = a (.wire 825 49) ∧ a (.wire 79 7) = a (.wire 825 50) ∧ a (.wire 79 7) = a (.wire 825 52) ∧ a (.virt 15575) = a (.wire 825 53) ∧ a (.wire 79 7) = a (.wire 825 54) ∧ a (.wire 79 7) = a (.wire 825 56) ∧ a (.virt 15576) = a (.wire 825 57) ∧ a (.wire 79 7) = a (.wire 825 58) ∧ a (.wire 79 7) = a (.wire 825 60) ∧ a (.virt 15577) = a (.wire 825 61) ∧ a (.wire 79 7) = a (.wire 825 62) ∧ a (.wire 79 7) = a (.wire 825 64) ∧ a (.virt 15578) = a (.wire 825 65) ∧ a (.wire 79 7) = a (.wire 825 66) ∧ a (.wire 79 7) = a (.wire 825 68) ∧ a (.virt 15579) = a (.wire 825 69) ∧ a (.wire 79 7) = a (.wire 825 70) ∧ a (.wire 79 7) = a (.wire 825 72) ∧ a (.virt 15580) = a (.wire 825 73) ∧ a (.wire 79 7) = a (.wire 825 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1589, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1589, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1590 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 7) = a (.wire 825 76) ∧ a (.virt 15581) = a (.wire 825 77) ∧ a (.wire 79 7) = a (.wire 825 78) ∧ a (.wire 79 7) = a (.wire 826 0) ∧ a (.virt 15582) = a (.wire 826 1) ∧ a (.wire 79 7) = a (.wire 826 2) ∧ a (.wire 79 7) = a (.wire 826 4) ∧ a (.virt 15583) = a (.wire 826 5) ∧ a (.wire 79 7) = a (.wire 826 6) ∧ a (.wire 79 7) = a (.wire 826 8) ∧ a (.virt 15584) = a (.wire 826 9) ∧ a (.wire 79 7) = a (.wire 826 10) ∧ a (.wire 79 7) = a (.wire 826 12) ∧ a (.virt 15585) = a (.wire 826 13) ∧ a (.wire 79 7) = a (.wire 826 14) ∧ a (.wire 79 7) = a (.wire 826 16) ∧ a (.virt 15586) = a (.wire 826 17) ∧ a (.wire 79 7) = a (.wire 826 18) ∧ a (.wire 79 7) = a (.wire 826 20) ∧ a (.virt 15587) = a (.wire 826 21) ∧ a (.wire 79 7) = a (.wire 826 22) ∧ a (.wire 79 7) = a (.wire 826 24) ∧ a (.virt 15588) = a (.wire 826 25) ∧ a (.wire 79 7) = a (.wire 826 26) ∧ a (.wire 79 7) = a (.wire 826 28) ∧ a (.virt 15589) = a (.wire 826 29) ∧ a (.wire 79 7) = a (.wire 826 30) ∧ a (.wire 79 7) = a (.wire 826 32) ∧ a (.virt 15590) = a (.wire 826 33) ∧ a (.wire 79 7) = a (.wire 826 34) ∧ a (.wire 79 7) = a (.wire 826 36) ∧ a (.virt 15591) = a (.wire 826 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1590, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1590, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1591 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 7) = a (.wire 826 38) ∧ a (.wire 79 7) = a (.wire 826 40) ∧ a (.virt 15592) = a (.wire 826 41) ∧ a (.wire 79 7) = a (.wire 826 42) ∧ a (.wire 79 7) = a (.wire 826 44) ∧ a (.virt 15593) = a (.wire 826 45) ∧ a (.wire 79 7) = a (.wire 826 46) ∧ a (.wire 79 7) = a (.wire 826 48) ∧ a (.virt 15594) = a (.wire 826 49) ∧ a (.wire 79 7) = a (.wire 826 50) ∧ a (.wire 79 7) = a (.wire 826 52) ∧ a (.virt 15595) = a (.wire 826 53) ∧ a (.wire 79 7) = a (.wire 826 54) ∧ a (.wire 79 7) = a (.wire 826 56) ∧ a (.virt 15596) = a (.wire 826 57) ∧ a (.wire 79 7) = a (.wire 826 58) ∧ a (.wire 79 7) = a (.wire 826 60) ∧ a (.virt 15597) = a (.wire 826 61) ∧ a (.wire 79 7) = a (.wire 826 62) ∧ a (.wire 79 7) = a (.wire 826 64) ∧ a (.virt 15598) = a (.wire 826 65) ∧ a (.wire 79 7) = a (.wire 826 66) ∧ a (.wire 79 7) = a (.wire 826 68) ∧ a (.virt 15599) = a (.wire 826 69) ∧ a (.wire 79 7) = a (.wire 826 70) ∧ a (.wire 79 7) = a (.wire 826 72) ∧ a (.virt 15600) = a (.wire 826 73) ∧ a (.wire 79 7) = a (.wire 826 74) ∧ a (.wire 79 7) = a (.wire 826 76) ∧ a (.virt 15601) = a (.wire 826 77) ∧ a (.wire 79 7) = a (.wire 826 78) ∧ a (.wire 79 43) = a (.wire 827 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1591, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1591, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1592 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 15770) = a (.wire 827 1) ∧ a (.wire 79 43) = a (.wire 827 2) ∧ a (.wire 79 43) = a (.wire 827 4) ∧ a (.virt 15771) = a (.wire 827 5) ∧ a (.wire 79 43) = a (.wire 827 6) ∧ a (.wire 79 43) = a (.wire 827 8) ∧ a (.virt 15772) = a (.wire 827 9) ∧ a (.wire 79 43) = a (.wire 827 10) ∧ a (.wire 79 43) = a (.wire 827 12) ∧ a (.virt 15773) = a (.wire 827 13) ∧ a (.wire 79 43) = a (.wire 827 14) ∧ a (.wire 79 43) = a (.wire 827 16) ∧ a (.virt 15774) = a (.wire 827 17) ∧ a (.wire 79 43) = a (.wire 827 18) ∧ a (.wire 79 43) = a (.wire 827 20) ∧ a (.virt 15775) = a (.wire 827 21) ∧ a (.wire 79 43) = a (.wire 827 22) ∧ a (.wire 79 43) = a (.wire 827 24) ∧ a (.virt 15776) = a (.wire 827 25) ∧ a (.wire 79 43) = a (.wire 827 26) ∧ a (.wire 79 43) = a (.wire 827 28) ∧ a (.virt 15777) = a (.wire 827 29) ∧ a (.wire 79 43) = a (.wire 827 30) ∧ a (.wire 79 43) = a (.wire 827 32) ∧ a (.virt 15778) = a (.wire 827 33) ∧ a (.wire 79 43) = a (.wire 827 34) ∧ a (.wire 79 43) = a (.wire 827 36) ∧ a (.virt 15779) = a (.wire 827 37) ∧ a (.wire 79 43) = a (.wire 827 38) ∧ a (.wire 79 43) = a (.wire 827 40) ∧ a (.virt 15780) = a (.wire 827 41) ∧ a (.wire 79 43) = a (.wire 827 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1592, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1592, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1593 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 43) = a (.wire 827 44) ∧ a (.virt 15781) = a (.wire 827 45) ∧ a (.wire 79 43) = a (.wire 827 46) ∧ a (.wire 79 43) = a (.wire 827 48) ∧ a (.virt 15782) = a (.wire 827 49) ∧ a (.wire 79 43) = a (.wire 827 50) ∧ a (.wire 79 43) = a (.wire 827 52) ∧ a (.virt 15783) = a (.wire 827 53) ∧ a (.wire 79 43) = a (.wire 827 54) ∧ a (.wire 79 43) = a (.wire 827 56) ∧ a (.virt 15784) = a (.wire 827 57) ∧ a (.wire 79 43) = a (.wire 827 58) ∧ a (.wire 79 43) = a (.wire 827 60) ∧ a (.virt 15785) = a (.wire 827 61) ∧ a (.wire 79 43) = a (.wire 827 62) ∧ a (.wire 79 43) = a (.wire 827 64) ∧ a (.virt 15786) = a (.wire 827 65) ∧ a (.wire 79 43) = a (.wire 827 66) ∧ a (.wire 79 43) = a (.wire 827 68) ∧ a (.virt 15787) = a (.wire 827 69) ∧ a (.wire 79 43) = a (.wire 827 70) ∧ a (.wire 79 43) = a (.wire 827 72) ∧ a (.virt 15788) = a (.wire 827 73) ∧ a (.wire 79 43) = a (.wire 827 74) ∧ a (.wire 79 43) = a (.wire 827 76) ∧ a (.virt 15789) = a (.wire 827 77) ∧ a (.wire 79 43) = a (.wire 827 78) ∧ a (.wire 79 43) = a (.wire 828 0) ∧ a (.virt 15790) = a (.wire 828 1) ∧ a (.wire 79 43) = a (.wire 828 2) ∧ a (.wire 79 43) = a (.wire 828 4) ∧ a (.virt 15791) = a (.wire 828 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1593, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1593, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1594 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 43) = a (.wire 828 6) ∧ a (.wire 79 43) = a (.wire 828 8) ∧ a (.virt 15792) = a (.wire 828 9) ∧ a (.wire 79 43) = a (.wire 828 10) ∧ a (.wire 79 43) = a (.wire 828 12) ∧ a (.virt 15793) = a (.wire 828 13) ∧ a (.wire 79 43) = a (.wire 828 14) ∧ a (.wire 79 43) = a (.wire 828 16) ∧ a (.virt 15794) = a (.wire 828 17) ∧ a (.wire 79 43) = a (.wire 828 18) ∧ a (.wire 79 43) = a (.wire 828 20) ∧ a (.virt 15795) = a (.wire 828 21) ∧ a (.wire 79 43) = a (.wire 828 22) ∧ a (.wire 79 43) = a (.wire 828 24) ∧ a (.virt 15796) = a (.wire 828 25) ∧ a (.wire 79 43) = a (.wire 828 26) ∧ a (.wire 79 43) = a (.wire 828 28) ∧ a (.virt 15797) = a (.wire 828 29) ∧ a (.wire 79 43) = a (.wire 828 30) ∧ a (.wire 79 43) = a (.wire 828 32) ∧ a (.virt 15798) = a (.wire 828 33) ∧ a (.wire 79 43) = a (.wire 828 34) ∧ a (.wire 79 43) = a (.wire 828 36) ∧ a (.virt 15799) = a (.wire 828 37) ∧ a (.wire 79 43) = a (.wire 828 38) ∧ a (.wire 79 43) = a (.wire 828 40) ∧ a (.virt 15800) = a (.wire 828 41) ∧ a (.wire 79 43) = a (.wire 828 42) ∧ a (.wire 79 43) = a (.wire 828 44) ∧ a (.virt 15801) = a (.wire 828 45) ∧ a (.wire 79 43) = a (.wire 828 46) ∧ a (.wire 79 79) = a (.wire 828 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1594, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1594, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1595 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 15970) = a (.wire 828 49) ∧ a (.wire 79 79) = a (.wire 828 50) ∧ a (.wire 79 79) = a (.wire 828 52) ∧ a (.virt 15971) = a (.wire 828 53) ∧ a (.wire 79 79) = a (.wire 828 54) ∧ a (.wire 79 79) = a (.wire 828 56) ∧ a (.virt 15972) = a (.wire 828 57) ∧ a (.wire 79 79) = a (.wire 828 58) ∧ a (.wire 79 79) = a (.wire 828 60) ∧ a (.virt 15973) = a (.wire 828 61) ∧ a (.wire 79 79) = a (.wire 828 62) ∧ a (.wire 79 79) = a (.wire 828 64) ∧ a (.virt 15974) = a (.wire 828 65) ∧ a (.wire 79 79) = a (.wire 828 66) ∧ a (.wire 79 79) = a (.wire 828 68) ∧ a (.virt 15975) = a (.wire 828 69) ∧ a (.wire 79 79) = a (.wire 828 70) ∧ a (.wire 79 79) = a (.wire 828 72) ∧ a (.virt 15976) = a (.wire 828 73) ∧ a (.wire 79 79) = a (.wire 828 74) ∧ a (.wire 79 79) = a (.wire 828 76) ∧ a (.virt 15977) = a (.wire 828 77) ∧ a (.wire 79 79) = a (.wire 828 78) ∧ a (.wire 79 79) = a (.wire 829 0) ∧ a (.virt 15978) = a (.wire 829 1) ∧ a (.wire 79 79) = a (.wire 829 2) ∧ a (.wire 79 79) = a (.wire 829 4) ∧ a (.virt 15979) = a (.wire 829 5) ∧ a (.wire 79 79) = a (.wire 829 6) ∧ a (.wire 79 79) = a (.wire 829 8) ∧ a (.virt 15980) = a (.wire 829 9) ∧ a (.wire 79 79) = a (.wire 829 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1595, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1595, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1596 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 79) = a (.wire 829 12) ∧ a (.virt 15981) = a (.wire 829 13) ∧ a (.wire 79 79) = a (.wire 829 14) ∧ a (.wire 79 79) = a (.wire 829 16) ∧ a (.virt 15982) = a (.wire 829 17) ∧ a (.wire 79 79) = a (.wire 829 18) ∧ a (.wire 79 79) = a (.wire 829 20) ∧ a (.virt 15983) = a (.wire 829 21) ∧ a (.wire 79 79) = a (.wire 829 22) ∧ a (.wire 79 79) = a (.wire 829 24) ∧ a (.virt 15984) = a (.wire 829 25) ∧ a (.wire 79 79) = a (.wire 829 26) ∧ a (.wire 79 79) = a (.wire 829 28) ∧ a (.virt 15985) = a (.wire 829 29) ∧ a (.wire 79 79) = a (.wire 829 30) ∧ a (.wire 79 79) = a (.wire 829 32) ∧ a (.virt 15986) = a (.wire 829 33) ∧ a (.wire 79 79) = a (.wire 829 34) ∧ a (.wire 79 79) = a (.wire 829 36) ∧ a (.virt 15987) = a (.wire 829 37) ∧ a (.wire 79 79) = a (.wire 829 38) ∧ a (.wire 79 79) = a (.wire 829 40) ∧ a (.virt 15988) = a (.wire 829 41) ∧ a (.wire 79 79) = a (.wire 829 42) ∧ a (.wire 79 79) = a (.wire 829 44) ∧ a (.virt 15989) = a (.wire 829 45) ∧ a (.wire 79 79) = a (.wire 829 46) ∧ a (.wire 79 79) = a (.wire 829 48) ∧ a (.virt 15990) = a (.wire 829 49) ∧ a (.wire 79 79) = a (.wire 829 50) ∧ a (.wire 79 79) = a (.wire 829 52) ∧ a (.virt 15991) = a (.wire 829 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1596, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1596, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1597 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 79 79) = a (.wire 829 54) ∧ a (.wire 79 79) = a (.wire 829 56) ∧ a (.virt 15992) = a (.wire 829 57) ∧ a (.wire 79 79) = a (.wire 829 58) ∧ a (.wire 79 79) = a (.wire 829 60) ∧ a (.virt 15993) = a (.wire 829 61) ∧ a (.wire 79 79) = a (.wire 829 62) ∧ a (.wire 79 79) = a (.wire 829 64) ∧ a (.virt 15994) = a (.wire 829 65) ∧ a (.wire 79 79) = a (.wire 829 66) ∧ a (.wire 79 79) = a (.wire 829 68) ∧ a (.virt 15995) = a (.wire 829 69) ∧ a (.wire 79 79) = a (.wire 829 70) ∧ a (.wire 79 79) = a (.wire 829 72) ∧ a (.virt 15996) = a (.wire 829 73) ∧ a (.wire 79 79) = a (.wire 829 74) ∧ a (.wire 79 79) = a (.wire 829 76) ∧ a (.virt 15997) = a (.wire 829 77) ∧ a (.wire 79 79) = a (.wire 829 78) ∧ a (.wire 79 79) = a (.wire 830 0) ∧ a (.virt 15998) = a (.wire 830 1) ∧ a (.wire 79 79) = a (.wire 830 2) ∧ a (.wire 79 79) = a (.wire 830 4) ∧ a (.virt 15999) = a (.wire 830 5) ∧ a (.wire 79 79) = a (.wire 830 6) ∧ a (.wire 79 79) = a (.wire 830 8) ∧ a (.virt 16000) = a (.wire 830 9) ∧ a (.wire 79 79) = a (.wire 830 10) ∧ a (.wire 79 79) = a (.wire 830 12) ∧ a (.virt 16001) = a (.wire 830 13) ∧ a (.wire 79 79) = a (.wire 830 14) ∧ a (.wire 81 35) = a (.wire 830 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1597, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1597, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1598 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 16170) = a (.wire 830 17) ∧ a (.wire 81 35) = a (.wire 830 18) ∧ a (.wire 81 35) = a (.wire 830 20) ∧ a (.virt 16171) = a (.wire 830 21) ∧ a (.wire 81 35) = a (.wire 830 22) ∧ a (.wire 81 35) = a (.wire 830 24) ∧ a (.virt 16172) = a (.wire 830 25) ∧ a (.wire 81 35) = a (.wire 830 26) ∧ a (.wire 81 35) = a (.wire 830 28) ∧ a (.virt 16173) = a (.wire 830 29) ∧ a (.wire 81 35) = a (.wire 830 30) ∧ a (.wire 81 35) = a (.wire 830 32) ∧ a (.virt 16174) = a (.wire 830 33) ∧ a (.wire 81 35) = a (.wire 830 34) ∧ a (.wire 81 35) = a (.wire 830 36) ∧ a (.virt 16175) = a (.wire 830 37) ∧ a (.wire 81 35) = a (.wire 830 38) ∧ a (.wire 81 35) = a (.wire 830 40) ∧ a (.virt 16176) = a (.wire 830 41) ∧ a (.wire 81 35) = a (.wire 830 42) ∧ a (.wire 81 35) = a (.wire 830 44) ∧ a (.virt 16177) = a (.wire 830 45) ∧ a (.wire 81 35) = a (.wire 830 46) ∧ a (.wire 81 35) = a (.wire 830 48) ∧ a (.virt 16178) = a (.wire 830 49) ∧ a (.wire 81 35) = a (.wire 830 50) ∧ a (.wire 81 35) = a (.wire 830 52) ∧ a (.virt 16179) = a (.wire 830 53) ∧ a (.wire 81 35) = a (.wire 830 54) ∧ a (.wire 81 35) = a (.wire 830 56) ∧ a (.virt 16180) = a (.wire 830 57) ∧ a (.wire 81 35) = a (.wire 830 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1598, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1598, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1599 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 81 35) = a (.wire 830 60) ∧ a (.virt 16181) = a (.wire 830 61) ∧ a (.wire 81 35) = a (.wire 830 62) ∧ a (.wire 81 35) = a (.wire 830 64) ∧ a (.virt 16182) = a (.wire 830 65) ∧ a (.wire 81 35) = a (.wire 830 66) ∧ a (.wire 81 35) = a (.wire 830 68) ∧ a (.virt 16183) = a (.wire 830 69) ∧ a (.wire 81 35) = a (.wire 830 70) ∧ a (.wire 81 35) = a (.wire 830 72) ∧ a (.virt 16184) = a (.wire 830 73) ∧ a (.wire 81 35) = a (.wire 830 74) ∧ a (.wire 81 35) = a (.wire 830 76) ∧ a (.virt 16185) = a (.wire 830 77) ∧ a (.wire 81 35) = a (.wire 830 78) ∧ a (.wire 81 35) = a (.wire 831 0) ∧ a (.virt 16186) = a (.wire 831 1) ∧ a (.wire 81 35) = a (.wire 831 2) ∧ a (.wire 81 35) = a (.wire 831 4) ∧ a (.virt 16187) = a (.wire 831 5) ∧ a (.wire 81 35) = a (.wire 831 6) ∧ a (.wire 81 35) = a (.wire 831 8) ∧ a (.virt 16188) = a (.wire 831 9) ∧ a (.wire 81 35) = a (.wire 831 10) ∧ a (.wire 81 35) = a (.wire 831 12) ∧ a (.virt 16189) = a (.wire 831 13) ∧ a (.wire 81 35) = a (.wire 831 14) ∧ a (.wire 81 35) = a (.wire 831 16) ∧ a (.virt 16190) = a (.wire 831 17) ∧ a (.wire 81 35) = a (.wire 831 18) ∧ a (.wire 81 35) = a (.wire 831 20) ∧ a (.virt 16191) = a (.wire 831 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1599, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1599, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1600 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 81 35) = a (.wire 831 22) ∧ a (.wire 81 35) = a (.wire 831 24) ∧ a (.virt 16192) = a (.wire 831 25) ∧ a (.wire 81 35) = a (.wire 831 26) ∧ a (.wire 81 35) = a (.wire 831 28) ∧ a (.virt 16193) = a (.wire 831 29) ∧ a (.wire 81 35) = a (.wire 831 30) ∧ a (.wire 81 35) = a (.wire 831 32) ∧ a (.virt 16194) = a (.wire 831 33) ∧ a (.wire 81 35) = a (.wire 831 34) ∧ a (.wire 81 35) = a (.wire 831 36) ∧ a (.virt 16195) = a (.wire 831 37) ∧ a (.wire 81 35) = a (.wire 831 38) ∧ a (.wire 81 35) = a (.wire 831 40) ∧ a (.virt 16196) = a (.wire 831 41) ∧ a (.wire 81 35) = a (.wire 831 42) ∧ a (.wire 81 35) = a (.wire 831 44) ∧ a (.virt 16197) = a (.wire 831 45) ∧ a (.wire 81 35) = a (.wire 831 46) ∧ a (.wire 81 35) = a (.wire 831 48) ∧ a (.virt 16198) = a (.wire 831 49) ∧ a (.wire 81 35) = a (.wire 831 50) ∧ a (.wire 81 35) = a (.wire 831 52) ∧ a (.virt 16199) = a (.wire 831 53) ∧ a (.wire 81 35) = a (.wire 831 54) ∧ a (.wire 81 35) = a (.wire 831 56) ∧ a (.virt 16200) = a (.wire 831 57) ∧ a (.wire 81 35) = a (.wire 831 58) ∧ a (.wire 81 35) = a (.wire 831 60) ∧ a (.virt 16201) = a (.wire 831 61) ∧ a (.wire 81 35) = a (.wire 831 62) ∧ a (.wire 81 71) = a (.wire 831 64) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1600, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1600, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1601 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 16370) = a (.wire 831 65) ∧ a (.wire 81 71) = a (.wire 831 66) ∧ a (.wire 81 71) = a (.wire 831 68) ∧ a (.virt 16371) = a (.wire 831 69) ∧ a (.wire 81 71) = a (.wire 831 70) ∧ a (.wire 81 71) = a (.wire 831 72) ∧ a (.virt 16372) = a (.wire 831 73) ∧ a (.wire 81 71) = a (.wire 831 74) ∧ a (.wire 81 71) = a (.wire 831 76) ∧ a (.virt 16373) = a (.wire 831 77) ∧ a (.wire 81 71) = a (.wire 831 78) ∧ a (.wire 81 71) = a (.wire 832 0) ∧ a (.virt 16374) = a (.wire 832 1) ∧ a (.wire 81 71) = a (.wire 832 2) ∧ a (.wire 81 71) = a (.wire 832 4) ∧ a (.virt 16375) = a (.wire 832 5) ∧ a (.wire 81 71) = a (.wire 832 6) ∧ a (.wire 81 71) = a (.wire 832 8) ∧ a (.virt 16376) = a (.wire 832 9) ∧ a (.wire 81 71) = a (.wire 832 10) ∧ a (.wire 81 71) = a (.wire 832 12) ∧ a (.virt 16377) = a (.wire 832 13) ∧ a (.wire 81 71) = a (.wire 832 14) ∧ a (.wire 81 71) = a (.wire 832 16) ∧ a (.virt 16378) = a (.wire 832 17) ∧ a (.wire 81 71) = a (.wire 832 18) ∧ a (.wire 81 71) = a (.wire 832 20) ∧ a (.virt 16379) = a (.wire 832 21) ∧ a (.wire 81 71) = a (.wire 832 22) ∧ a (.wire 81 71) = a (.wire 832 24) ∧ a (.virt 16380) = a (.wire 832 25) ∧ a (.wire 81 71) = a (.wire 832 26) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1601, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1601, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1602 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 81 71) = a (.wire 832 28) ∧ a (.virt 16381) = a (.wire 832 29) ∧ a (.wire 81 71) = a (.wire 832 30) ∧ a (.wire 81 71) = a (.wire 832 32) ∧ a (.virt 16382) = a (.wire 832 33) ∧ a (.wire 81 71) = a (.wire 832 34) ∧ a (.wire 81 71) = a (.wire 832 36) ∧ a (.virt 16383) = a (.wire 832 37) ∧ a (.wire 81 71) = a (.wire 832 38) ∧ a (.wire 81 71) = a (.wire 832 40) ∧ a (.virt 16384) = a (.wire 832 41) ∧ a (.wire 81 71) = a (.wire 832 42) ∧ a (.wire 81 71) = a (.wire 832 44) ∧ a (.virt 16385) = a (.wire 832 45) ∧ a (.wire 81 71) = a (.wire 832 46) ∧ a (.wire 81 71) = a (.wire 832 48) ∧ a (.virt 16386) = a (.wire 832 49) ∧ a (.wire 81 71) = a (.wire 832 50) ∧ a (.wire 81 71) = a (.wire 832 52) ∧ a (.virt 16387) = a (.wire 832 53) ∧ a (.wire 81 71) = a (.wire 832 54) ∧ a (.wire 81 71) = a (.wire 832 56) ∧ a (.virt 16388) = a (.wire 832 57) ∧ a (.wire 81 71) = a (.wire 832 58) ∧ a (.wire 81 71) = a (.wire 832 60) ∧ a (.virt 16389) = a (.wire 832 61) ∧ a (.wire 81 71) = a (.wire 832 62) ∧ a (.wire 81 71) = a (.wire 832 64) ∧ a (.virt 16390) = a (.wire 832 65) ∧ a (.wire 81 71) = a (.wire 832 66) ∧ a (.wire 81 71) = a (.wire 832 68) ∧ a (.virt 16391) = a (.wire 832 69) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1602, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1602, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1603 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 81 71) = a (.wire 832 70) ∧ a (.wire 81 71) = a (.wire 832 72) ∧ a (.virt 16392) = a (.wire 832 73) ∧ a (.wire 81 71) = a (.wire 832 74) ∧ a (.wire 81 71) = a (.wire 832 76) ∧ a (.virt 16393) = a (.wire 832 77) ∧ a (.wire 81 71) = a (.wire 832 78) ∧ a (.wire 81 71) = a (.wire 833 0) ∧ a (.virt 16394) = a (.wire 833 1) ∧ a (.wire 81 71) = a (.wire 833 2) ∧ a (.wire 81 71) = a (.wire 833 4) ∧ a (.virt 16395) = a (.wire 833 5) ∧ a (.wire 81 71) = a (.wire 833 6) ∧ a (.wire 81 71) = a (.wire 833 8) ∧ a (.virt 16396) = a (.wire 833 9) ∧ a (.wire 81 71) = a (.wire 833 10) ∧ a (.wire 81 71) = a (.wire 833 12) ∧ a (.virt 16397) = a (.wire 833 13) ∧ a (.wire 81 71) = a (.wire 833 14) ∧ a (.wire 81 71) = a (.wire 833 16) ∧ a (.virt 16398) = a (.wire 833 17) ∧ a (.wire 81 71) = a (.wire 833 18) ∧ a (.wire 81 71) = a (.wire 833 20) ∧ a (.virt 16399) = a (.wire 833 21) ∧ a (.wire 81 71) = a (.wire 833 22) ∧ a (.wire 81 71) = a (.wire 833 24) ∧ a (.virt 16400) = a (.wire 833 25) ∧ a (.wire 81 71) = a (.wire 833 26) ∧ a (.wire 81 71) = a (.wire 833 28) ∧ a (.virt 16401) = a (.wire 833 29) ∧ a (.wire 81 71) = a (.wire 833 30) ∧ a (.wire 83 27) = a (.wire 833 32) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1603, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1603, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1604 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 16570) = a (.wire 833 33) ∧ a (.wire 83 27) = a (.wire 833 34) ∧ a (.wire 83 27) = a (.wire 833 36) ∧ a (.virt 16571) = a (.wire 833 37) ∧ a (.wire 83 27) = a (.wire 833 38) ∧ a (.wire 83 27) = a (.wire 833 40) ∧ a (.virt 16572) = a (.wire 833 41) ∧ a (.wire 83 27) = a (.wire 833 42) ∧ a (.wire 83 27) = a (.wire 833 44) ∧ a (.virt 16573) = a (.wire 833 45) ∧ a (.wire 83 27) = a (.wire 833 46) ∧ a (.wire 83 27) = a (.wire 833 48) ∧ a (.virt 16574) = a (.wire 833 49) ∧ a (.wire 83 27) = a (.wire 833 50) ∧ a (.wire 83 27) = a (.wire 833 52) ∧ a (.virt 16575) = a (.wire 833 53) ∧ a (.wire 83 27) = a (.wire 833 54) ∧ a (.wire 83 27) = a (.wire 833 56) ∧ a (.virt 16576) = a (.wire 833 57) ∧ a (.wire 83 27) = a (.wire 833 58) ∧ a (.wire 83 27) = a (.wire 833 60) ∧ a (.virt 16577) = a (.wire 833 61) ∧ a (.wire 83 27) = a (.wire 833 62) ∧ a (.wire 83 27) = a (.wire 833 64) ∧ a (.virt 16578) = a (.wire 833 65) ∧ a (.wire 83 27) = a (.wire 833 66) ∧ a (.wire 83 27) = a (.wire 833 68) ∧ a (.virt 16579) = a (.wire 833 69) ∧ a (.wire 83 27) = a (.wire 833 70) ∧ a (.wire 83 27) = a (.wire 833 72) ∧ a (.virt 16580) = a (.wire 833 73) ∧ a (.wire 83 27) = a (.wire 833 74) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1604, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1604, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1605 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 83 27) = a (.wire 833 76) ∧ a (.virt 16581) = a (.wire 833 77) ∧ a (.wire 83 27) = a (.wire 833 78) ∧ a (.wire 83 27) = a (.wire 834 0) ∧ a (.virt 16582) = a (.wire 834 1) ∧ a (.wire 83 27) = a (.wire 834 2) ∧ a (.wire 83 27) = a (.wire 834 4) ∧ a (.virt 16583) = a (.wire 834 5) ∧ a (.wire 83 27) = a (.wire 834 6) ∧ a (.wire 83 27) = a (.wire 834 8) ∧ a (.virt 16584) = a (.wire 834 9) ∧ a (.wire 83 27) = a (.wire 834 10) ∧ a (.wire 83 27) = a (.wire 834 12) ∧ a (.virt 16585) = a (.wire 834 13) ∧ a (.wire 83 27) = a (.wire 834 14) ∧ a (.wire 83 27) = a (.wire 834 16) ∧ a (.virt 16586) = a (.wire 834 17) ∧ a (.wire 83 27) = a (.wire 834 18) ∧ a (.wire 83 27) = a (.wire 834 20) ∧ a (.virt 16587) = a (.wire 834 21) ∧ a (.wire 83 27) = a (.wire 834 22) ∧ a (.wire 83 27) = a (.wire 834 24) ∧ a (.virt 16588) = a (.wire 834 25) ∧ a (.wire 83 27) = a (.wire 834 26) ∧ a (.wire 83 27) = a (.wire 834 28) ∧ a (.virt 16589) = a (.wire 834 29) ∧ a (.wire 83 27) = a (.wire 834 30) ∧ a (.wire 83 27) = a (.wire 834 32) ∧ a (.virt 16590) = a (.wire 834 33) ∧ a (.wire 83 27) = a (.wire 834 34) ∧ a (.wire 83 27) = a (.wire 834 36) ∧ a (.virt 16591) = a (.wire 834 37) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1605, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1605, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1606 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 83 27) = a (.wire 834 38) ∧ a (.wire 83 27) = a (.wire 834 40) ∧ a (.virt 16592) = a (.wire 834 41) ∧ a (.wire 83 27) = a (.wire 834 42) ∧ a (.wire 83 27) = a (.wire 834 44) ∧ a (.virt 16593) = a (.wire 834 45) ∧ a (.wire 83 27) = a (.wire 834 46) ∧ a (.wire 83 27) = a (.wire 834 48) ∧ a (.virt 16594) = a (.wire 834 49) ∧ a (.wire 83 27) = a (.wire 834 50) ∧ a (.wire 83 27) = a (.wire 834 52) ∧ a (.virt 16595) = a (.wire 834 53) ∧ a (.wire 83 27) = a (.wire 834 54) ∧ a (.wire 83 27) = a (.wire 834 56) ∧ a (.virt 16596) = a (.wire 834 57) ∧ a (.wire 83 27) = a (.wire 834 58) ∧ a (.wire 83 27) = a (.wire 834 60) ∧ a (.virt 16597) = a (.wire 834 61) ∧ a (.wire 83 27) = a (.wire 834 62) ∧ a (.wire 83 27) = a (.wire 834 64) ∧ a (.virt 16598) = a (.wire 834 65) ∧ a (.wire 83 27) = a (.wire 834 66) ∧ a (.wire 83 27) = a (.wire 834 68) ∧ a (.virt 16599) = a (.wire 834 69) ∧ a (.wire 83 27) = a (.wire 834 70) ∧ a (.wire 83 27) = a (.wire 834 72) ∧ a (.virt 16600) = a (.wire 834 73) ∧ a (.wire 83 27) = a (.wire 834 74) ∧ a (.wire 83 27) = a (.wire 834 76) ∧ a (.virt 16601) = a (.wire 834 77) ∧ a (.wire 83 27) = a (.wire 834 78) ∧ a (.wire 83 63) = a (.wire 835 0) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1606, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1606, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1607 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 16770) = a (.wire 835 1) ∧ a (.wire 83 63) = a (.wire 835 2) ∧ a (.wire 83 63) = a (.wire 835 4) ∧ a (.virt 16771) = a (.wire 835 5) ∧ a (.wire 83 63) = a (.wire 835 6) ∧ a (.wire 83 63) = a (.wire 835 8) ∧ a (.virt 16772) = a (.wire 835 9) ∧ a (.wire 83 63) = a (.wire 835 10) ∧ a (.wire 83 63) = a (.wire 835 12) ∧ a (.virt 16773) = a (.wire 835 13) ∧ a (.wire 83 63) = a (.wire 835 14) ∧ a (.wire 83 63) = a (.wire 835 16) ∧ a (.virt 16774) = a (.wire 835 17) ∧ a (.wire 83 63) = a (.wire 835 18) ∧ a (.wire 83 63) = a (.wire 835 20) ∧ a (.virt 16775) = a (.wire 835 21) ∧ a (.wire 83 63) = a (.wire 835 22) ∧ a (.wire 83 63) = a (.wire 835 24) ∧ a (.virt 16776) = a (.wire 835 25) ∧ a (.wire 83 63) = a (.wire 835 26) ∧ a (.wire 83 63) = a (.wire 835 28) ∧ a (.virt 16777) = a (.wire 835 29) ∧ a (.wire 83 63) = a (.wire 835 30) ∧ a (.wire 83 63) = a (.wire 835 32) ∧ a (.virt 16778) = a (.wire 835 33) ∧ a (.wire 83 63) = a (.wire 835 34) ∧ a (.wire 83 63) = a (.wire 835 36) ∧ a (.virt 16779) = a (.wire 835 37) ∧ a (.wire 83 63) = a (.wire 835 38) ∧ a (.wire 83 63) = a (.wire 835 40) ∧ a (.virt 16780) = a (.wire 835 41) ∧ a (.wire 83 63) = a (.wire 835 42) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1607, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1607, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1608 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 83 63) = a (.wire 835 44) ∧ a (.virt 16781) = a (.wire 835 45) ∧ a (.wire 83 63) = a (.wire 835 46) ∧ a (.wire 83 63) = a (.wire 835 48) ∧ a (.virt 16782) = a (.wire 835 49) ∧ a (.wire 83 63) = a (.wire 835 50) ∧ a (.wire 83 63) = a (.wire 835 52) ∧ a (.virt 16783) = a (.wire 835 53) ∧ a (.wire 83 63) = a (.wire 835 54) ∧ a (.wire 83 63) = a (.wire 835 56) ∧ a (.virt 16784) = a (.wire 835 57) ∧ a (.wire 83 63) = a (.wire 835 58) ∧ a (.wire 83 63) = a (.wire 835 60) ∧ a (.virt 16785) = a (.wire 835 61) ∧ a (.wire 83 63) = a (.wire 835 62) ∧ a (.wire 83 63) = a (.wire 835 64) ∧ a (.virt 16786) = a (.wire 835 65) ∧ a (.wire 83 63) = a (.wire 835 66) ∧ a (.wire 83 63) = a (.wire 835 68) ∧ a (.virt 16787) = a (.wire 835 69) ∧ a (.wire 83 63) = a (.wire 835 70) ∧ a (.wire 83 63) = a (.wire 835 72) ∧ a (.virt 16788) = a (.wire 835 73) ∧ a (.wire 83 63) = a (.wire 835 74) ∧ a (.wire 83 63) = a (.wire 835 76) ∧ a (.virt 16789) = a (.wire 835 77) ∧ a (.wire 83 63) = a (.wire 835 78) ∧ a (.wire 83 63) = a (.wire 836 0) ∧ a (.virt 16790) = a (.wire 836 1) ∧ a (.wire 83 63) = a (.wire 836 2) ∧ a (.wire 83 63) = a (.wire 836 4) ∧ a (.virt 16791) = a (.wire 836 5) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1608, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1608, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1609 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 83 63) = a (.wire 836 6) ∧ a (.wire 83 63) = a (.wire 836 8) ∧ a (.virt 16792) = a (.wire 836 9) ∧ a (.wire 83 63) = a (.wire 836 10) ∧ a (.wire 83 63) = a (.wire 836 12) ∧ a (.virt 16793) = a (.wire 836 13) ∧ a (.wire 83 63) = a (.wire 836 14) ∧ a (.wire 83 63) = a (.wire 836 16) ∧ a (.virt 16794) = a (.wire 836 17) ∧ a (.wire 83 63) = a (.wire 836 18) ∧ a (.wire 83 63) = a (.wire 836 20) ∧ a (.virt 16795) = a (.wire 836 21) ∧ a (.wire 83 63) = a (.wire 836 22) ∧ a (.wire 83 63) = a (.wire 836 24) ∧ a (.virt 16796) = a (.wire 836 25) ∧ a (.wire 83 63) = a (.wire 836 26) ∧ a (.wire 83 63) = a (.wire 836 28) ∧ a (.virt 16797) = a (.wire 836 29) ∧ a (.wire 83 63) = a (.wire 836 30) ∧ a (.wire 83 63) = a (.wire 836 32) ∧ a (.virt 16798) = a (.wire 836 33) ∧ a (.wire 83 63) = a (.wire 836 34) ∧ a (.wire 83 63) = a (.wire 836 36) ∧ a (.virt 16799) = a (.wire 836 37) ∧ a (.wire 83 63) = a (.wire 836 38) ∧ a (.wire 83 63) = a (.wire 836 40) ∧ a (.virt 16800) = a (.wire 836 41) ∧ a (.wire 83 63) = a (.wire 836 42) ∧ a (.wire 83 63) = a (.wire 836 44) ∧ a (.virt 16801) = a (.wire 836 45) ∧ a (.wire 83 63) = a (.wire 836 46) ∧ a (.wire 86 19) = a (.wire 836 48) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1609, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq))))))))))
  simp only [publicBatchWrapper86.copies1609, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1610 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 16970) = a (.wire 836 49) ∧ a (.wire 86 19) = a (.wire 836 50) ∧ a (.wire 86 19) = a (.wire 836 52) ∧ a (.virt 16971) = a (.wire 836 53) ∧ a (.wire 86 19) = a (.wire 836 54) ∧ a (.wire 86 19) = a (.wire 836 56) ∧ a (.virt 16972) = a (.wire 836 57) ∧ a (.wire 86 19) = a (.wire 836 58) ∧ a (.wire 86 19) = a (.wire 836 60) ∧ a (.virt 16973) = a (.wire 836 61) ∧ a (.wire 86 19) = a (.wire 836 62) ∧ a (.wire 86 19) = a (.wire 836 64) ∧ a (.virt 16974) = a (.wire 836 65) ∧ a (.wire 86 19) = a (.wire 836 66) ∧ a (.wire 86 19) = a (.wire 836 68) ∧ a (.virt 16975) = a (.wire 836 69) ∧ a (.wire 86 19) = a (.wire 836 70) ∧ a (.wire 86 19) = a (.wire 836 72) ∧ a (.virt 16976) = a (.wire 836 73) ∧ a (.wire 86 19) = a (.wire 836 74) ∧ a (.wire 86 19) = a (.wire 836 76) ∧ a (.virt 16977) = a (.wire 836 77) ∧ a (.wire 86 19) = a (.wire 836 78) ∧ a (.wire 86 19) = a (.wire 837 0) ∧ a (.virt 16978) = a (.wire 837 1) ∧ a (.wire 86 19) = a (.wire 837 2) ∧ a (.wire 86 19) = a (.wire 837 4) ∧ a (.virt 16979) = a (.wire 837 5) ∧ a (.wire 86 19) = a (.wire 837 6) ∧ a (.wire 86 19) = a (.wire 837 8) ∧ a (.virt 16980) = a (.wire 837 9) ∧ a (.wire 86 19) = a (.wire 837 10) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1610, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1610, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1611 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 19) = a (.wire 837 12) ∧ a (.virt 16981) = a (.wire 837 13) ∧ a (.wire 86 19) = a (.wire 837 14) ∧ a (.wire 86 19) = a (.wire 837 16) ∧ a (.virt 16982) = a (.wire 837 17) ∧ a (.wire 86 19) = a (.wire 837 18) ∧ a (.wire 86 19) = a (.wire 837 20) ∧ a (.virt 16983) = a (.wire 837 21) ∧ a (.wire 86 19) = a (.wire 837 22) ∧ a (.wire 86 19) = a (.wire 837 24) ∧ a (.virt 16984) = a (.wire 837 25) ∧ a (.wire 86 19) = a (.wire 837 26) ∧ a (.wire 86 19) = a (.wire 837 28) ∧ a (.virt 16985) = a (.wire 837 29) ∧ a (.wire 86 19) = a (.wire 837 30) ∧ a (.wire 86 19) = a (.wire 837 32) ∧ a (.virt 16986) = a (.wire 837 33) ∧ a (.wire 86 19) = a (.wire 837 34) ∧ a (.wire 86 19) = a (.wire 837 36) ∧ a (.virt 16987) = a (.wire 837 37) ∧ a (.wire 86 19) = a (.wire 837 38) ∧ a (.wire 86 19) = a (.wire 837 40) ∧ a (.virt 16988) = a (.wire 837 41) ∧ a (.wire 86 19) = a (.wire 837 42) ∧ a (.wire 86 19) = a (.wire 837 44) ∧ a (.virt 16989) = a (.wire 837 45) ∧ a (.wire 86 19) = a (.wire 837 46) ∧ a (.wire 86 19) = a (.wire 837 48) ∧ a (.virt 16990) = a (.wire 837 49) ∧ a (.wire 86 19) = a (.wire 837 50) ∧ a (.wire 86 19) = a (.wire 837 52) ∧ a (.virt 16991) = a (.wire 837 53) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1611, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1611, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1612 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 19) = a (.wire 837 54) ∧ a (.wire 86 19) = a (.wire 837 56) ∧ a (.virt 16992) = a (.wire 837 57) ∧ a (.wire 86 19) = a (.wire 837 58) ∧ a (.wire 86 19) = a (.wire 837 60) ∧ a (.virt 16993) = a (.wire 837 61) ∧ a (.wire 86 19) = a (.wire 837 62) ∧ a (.wire 86 19) = a (.wire 837 64) ∧ a (.virt 16994) = a (.wire 837 65) ∧ a (.wire 86 19) = a (.wire 837 66) ∧ a (.wire 86 19) = a (.wire 837 68) ∧ a (.virt 16995) = a (.wire 837 69) ∧ a (.wire 86 19) = a (.wire 837 70) ∧ a (.wire 86 19) = a (.wire 837 72) ∧ a (.virt 16996) = a (.wire 837 73) ∧ a (.wire 86 19) = a (.wire 837 74) ∧ a (.wire 86 19) = a (.wire 837 76) ∧ a (.virt 16997) = a (.wire 837 77) ∧ a (.wire 86 19) = a (.wire 837 78) ∧ a (.wire 86 19) = a (.wire 838 0) ∧ a (.virt 16998) = a (.wire 838 1) ∧ a (.wire 86 19) = a (.wire 838 2) ∧ a (.wire 86 19) = a (.wire 838 4) ∧ a (.virt 16999) = a (.wire 838 5) ∧ a (.wire 86 19) = a (.wire 838 6) ∧ a (.wire 86 19) = a (.wire 838 8) ∧ a (.virt 17000) = a (.wire 838 9) ∧ a (.wire 86 19) = a (.wire 838 10) ∧ a (.wire 86 19) = a (.wire 838 12) ∧ a (.virt 17001) = a (.wire 838 13) ∧ a (.wire 86 19) = a (.wire 838 14) ∧ a (.wire 86 55) = a (.wire 838 16) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1612, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1612, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1613 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.virt 17170) = a (.wire 838 17) ∧ a (.wire 86 55) = a (.wire 838 18) ∧ a (.wire 86 55) = a (.wire 838 20) ∧ a (.virt 17171) = a (.wire 838 21) ∧ a (.wire 86 55) = a (.wire 838 22) ∧ a (.wire 86 55) = a (.wire 838 24) ∧ a (.virt 17172) = a (.wire 838 25) ∧ a (.wire 86 55) = a (.wire 838 26) ∧ a (.wire 86 55) = a (.wire 838 28) ∧ a (.virt 17173) = a (.wire 838 29) ∧ a (.wire 86 55) = a (.wire 838 30) ∧ a (.wire 86 55) = a (.wire 838 32) ∧ a (.virt 17174) = a (.wire 838 33) ∧ a (.wire 86 55) = a (.wire 838 34) ∧ a (.wire 86 55) = a (.wire 838 36) ∧ a (.virt 17175) = a (.wire 838 37) ∧ a (.wire 86 55) = a (.wire 838 38) ∧ a (.wire 86 55) = a (.wire 838 40) ∧ a (.virt 17176) = a (.wire 838 41) ∧ a (.wire 86 55) = a (.wire 838 42) ∧ a (.wire 86 55) = a (.wire 838 44) ∧ a (.virt 17177) = a (.wire 838 45) ∧ a (.wire 86 55) = a (.wire 838 46) ∧ a (.wire 86 55) = a (.wire 838 48) ∧ a (.virt 17178) = a (.wire 838 49) ∧ a (.wire 86 55) = a (.wire 838 50) ∧ a (.wire 86 55) = a (.wire 838 52) ∧ a (.virt 17179) = a (.wire 838 53) ∧ a (.wire 86 55) = a (.wire 838 54) ∧ a (.wire 86 55) = a (.wire 838 56) ∧ a (.virt 17180) = a (.wire 838 57) ∧ a (.wire 86 55) = a (.wire 838 58) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1613, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1613, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1614 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 55) = a (.wire 838 60) ∧ a (.virt 17181) = a (.wire 838 61) ∧ a (.wire 86 55) = a (.wire 838 62) ∧ a (.wire 86 55) = a (.wire 838 64) ∧ a (.virt 17182) = a (.wire 838 65) ∧ a (.wire 86 55) = a (.wire 838 66) ∧ a (.wire 86 55) = a (.wire 838 68) ∧ a (.virt 17183) = a (.wire 838 69) ∧ a (.wire 86 55) = a (.wire 838 70) ∧ a (.wire 86 55) = a (.wire 838 72) ∧ a (.virt 17184) = a (.wire 838 73) ∧ a (.wire 86 55) = a (.wire 838 74) ∧ a (.wire 86 55) = a (.wire 838 76) ∧ a (.virt 17185) = a (.wire 838 77) ∧ a (.wire 86 55) = a (.wire 838 78) ∧ a (.wire 86 55) = a (.wire 839 0) ∧ a (.virt 17186) = a (.wire 839 1) ∧ a (.wire 86 55) = a (.wire 839 2) ∧ a (.wire 86 55) = a (.wire 839 4) ∧ a (.virt 17187) = a (.wire 839 5) ∧ a (.wire 86 55) = a (.wire 839 6) ∧ a (.wire 86 55) = a (.wire 839 8) ∧ a (.virt 17188) = a (.wire 839 9) ∧ a (.wire 86 55) = a (.wire 839 10) ∧ a (.wire 86 55) = a (.wire 839 12) ∧ a (.virt 17189) = a (.wire 839 13) ∧ a (.wire 86 55) = a (.wire 839 14) ∧ a (.wire 86 55) = a (.wire 839 16) ∧ a (.virt 17190) = a (.wire 839 17) ∧ a (.wire 86 55) = a (.wire 839 18) ∧ a (.wire 86 55) = a (.wire 839 20) ∧ a (.virt 17191) = a (.wire 839 21) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1614, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_left _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1614, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_copies1615 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 86 55) = a (.wire 839 22) ∧ a (.wire 86 55) = a (.wire 839 24) ∧ a (.virt 17192) = a (.wire 839 25) ∧ a (.wire 86 55) = a (.wire 839 26) ∧ a (.wire 86 55) = a (.wire 839 28) ∧ a (.virt 17193) = a (.wire 839 29) ∧ a (.wire 86 55) = a (.wire 839 30) ∧ a (.wire 86 55) = a (.wire 839 32) ∧ a (.virt 17194) = a (.wire 839 33) ∧ a (.wire 86 55) = a (.wire 839 34) ∧ a (.wire 86 55) = a (.wire 839 36) ∧ a (.virt 17195) = a (.wire 839 37) ∧ a (.wire 86 55) = a (.wire 839 38) ∧ a (.wire 86 55) = a (.wire 839 40) ∧ a (.virt 17196) = a (.wire 839 41) ∧ a (.wire 86 55) = a (.wire 839 42) ∧ a (.wire 86 55) = a (.wire 839 44) ∧ a (.virt 17197) = a (.wire 839 45) ∧ a (.wire 86 55) = a (.wire 839 46) ∧ a (.wire 86 55) = a (.wire 839 48) ∧ a (.virt 17198) = a (.wire 839 49) ∧ a (.wire 86 55) = a (.wire 839 50) ∧ a (.wire 86 55) = a (.wire 839 52) ∧ a (.virt 17199) = a (.wire 839 53) ∧ a (.wire 86 55) = a (.wire 839 54) ∧ a (.wire 86 55) = a (.wire 839 56) ∧ a (.virt 17200) = a (.wire 839 57) ∧ a (.wire 86 55) = a (.wire 839 58) ∧ a (.wire 86 55) = a (.wire 839 60) ∧ a (.virt 17201) = a (.wire 839 61) ∧ a (.wire 86 55) = a (.wire 839 62) := by
  have hc : ∀ q ∈ publicBatchWrapper86.copies1615, a q.1 = a q.2 := fun q hq => h.2.1 q (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ (List.mem_append_right _ hq)))))))))))
  simp only [publicBatchWrapper86.copies1615, List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true] at hc
  exact hc

theorem publicBatchWrapper86_row0 : (publicBatchWrapper86 p).rows[0]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row1 : (publicBatchWrapper86 p).rows[1]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row2 : (publicBatchWrapper86 p).rows[2]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row3 : (publicBatchWrapper86 p).rows[3]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row4 : (publicBatchWrapper86 p).rows[4]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row5 : (publicBatchWrapper86 p).rows[5]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row6 : (publicBatchWrapper86 p).rows[6]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row7 : (publicBatchWrapper86 p).rows[7]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row8 : (publicBatchWrapper86 p).rows[8]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row9 : (publicBatchWrapper86 p).rows[9]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row10 : (publicBatchWrapper86 p).rows[10]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row11 : (publicBatchWrapper86 p).rows[11]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row12 : (publicBatchWrapper86 p).rows[12]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row13 : (publicBatchWrapper86 p).rows[13]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row14 : (publicBatchWrapper86 p).rows[14]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row15 : (publicBatchWrapper86 p).rows[15]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row16 : (publicBatchWrapper86 p).rows[16]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row17 : (publicBatchWrapper86 p).rows[17]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row18 : (publicBatchWrapper86 p).rows[18]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row19 : (publicBatchWrapper86 p).rows[19]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row20 : (publicBatchWrapper86 p).rows[20]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row21 : (publicBatchWrapper86 p).rows[21]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row22 : (publicBatchWrapper86 p).rows[22]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row23 : (publicBatchWrapper86 p).rows[23]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row24 : (publicBatchWrapper86 p).rows[24]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row25 : (publicBatchWrapper86 p).rows[25]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row26 : (publicBatchWrapper86 p).rows[26]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row27 : (publicBatchWrapper86 p).rows[27]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row28 : (publicBatchWrapper86 p).rows[28]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row29 : (publicBatchWrapper86 p).rows[29]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row30 : (publicBatchWrapper86 p).rows[30]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row31 : (publicBatchWrapper86 p).rows[31]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row32 : (publicBatchWrapper86 p).rows[32]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row33 : (publicBatchWrapper86 p).rows[33]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row34 : (publicBatchWrapper86 p).rows[34]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row35 : (publicBatchWrapper86 p).rows[35]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row36 : (publicBatchWrapper86 p).rows[36]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row37 : (publicBatchWrapper86 p).rows[37]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row38 : (publicBatchWrapper86 p).rows[38]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row39 : (publicBatchWrapper86 p).rows[39]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row40 : (publicBatchWrapper86 p).rows[40]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row41 : (publicBatchWrapper86 p).rows[41]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row42 : (publicBatchWrapper86 p).rows[42]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row43 : (publicBatchWrapper86 p).rows[43]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row44 : (publicBatchWrapper86 p).rows[44]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row45 : (publicBatchWrapper86 p).rows[45]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row46 : (publicBatchWrapper86 p).rows[46]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row47 : (publicBatchWrapper86 p).rows[47]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row48 : (publicBatchWrapper86 p).rows[48]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row49 : (publicBatchWrapper86 p).rows[49]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row50 : (publicBatchWrapper86 p).rows[50]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row51 : (publicBatchWrapper86 p).rows[51]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row52 : (publicBatchWrapper86 p).rows[52]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row53 : (publicBatchWrapper86 p).rows[53]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row54 : (publicBatchWrapper86 p).rows[54]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row55 : (publicBatchWrapper86 p).rows[55]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row56 : (publicBatchWrapper86 p).rows[56]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row57 : (publicBatchWrapper86 p).rows[57]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row58 : (publicBatchWrapper86 p).rows[58]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row59 : (publicBatchWrapper86 p).rows[59]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row60 : (publicBatchWrapper86 p).rows[60]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row61 : (publicBatchWrapper86 p).rows[61]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row62 : (publicBatchWrapper86 p).rows[62]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row63 : (publicBatchWrapper86 p).rows[63]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row64 : (publicBatchWrapper86 p).rows[64]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row65 : (publicBatchWrapper86 p).rows[65]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row66 : (publicBatchWrapper86 p).rows[66]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row67 : (publicBatchWrapper86 p).rows[67]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row68 : (publicBatchWrapper86 p).rows[68]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row69 : (publicBatchWrapper86 p).rows[69]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row70 : (publicBatchWrapper86 p).rows[70]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row71 : (publicBatchWrapper86 p).rows[71]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row72 : (publicBatchWrapper86 p).rows[72]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row73 : (publicBatchWrapper86 p).rows[73]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row74 : (publicBatchWrapper86 p).rows[74]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row75 : (publicBatchWrapper86 p).rows[75]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row76 : (publicBatchWrapper86 p).rows[76]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row77 : (publicBatchWrapper86 p).rows[77]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row78 : (publicBatchWrapper86 p).rows[78]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row79 : (publicBatchWrapper86 p).rows[79]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row80 : (publicBatchWrapper86 p).rows[80]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row81 : (publicBatchWrapper86 p).rows[81]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row82 : (publicBatchWrapper86 p).rows[82]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row83 : (publicBatchWrapper86 p).rows[83]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row84 : (publicBatchWrapper86 p).rows[84]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row85 : (publicBatchWrapper86 p).rows[85]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row86 : (publicBatchWrapper86 p).rows[86]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row87 : (publicBatchWrapper86 p).rows[87]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row88 : (publicBatchWrapper86 p).rows[88]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row89 : (publicBatchWrapper86 p).rows[89]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row90 : (publicBatchWrapper86 p).rows[90]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row91 : (publicBatchWrapper86 p).rows[91]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row92 : (publicBatchWrapper86 p).rows[92]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row93 : (publicBatchWrapper86 p).rows[93]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row94 : (publicBatchWrapper86 p).rows[94]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row95 : (publicBatchWrapper86 p).rows[95]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row96 : (publicBatchWrapper86 p).rows[96]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row97 : (publicBatchWrapper86 p).rows[97]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row98 : (publicBatchWrapper86 p).rows[98]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row99 : (publicBatchWrapper86 p).rows[99]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row100 : (publicBatchWrapper86 p).rows[100]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row101 : (publicBatchWrapper86 p).rows[101]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row102 : (publicBatchWrapper86 p).rows[102]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row103 : (publicBatchWrapper86 p).rows[103]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row104 : (publicBatchWrapper86 p).rows[104]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row105 : (publicBatchWrapper86 p).rows[105]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row106 : (publicBatchWrapper86 p).rows[106]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row107 : (publicBatchWrapper86 p).rows[107]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row108 : (publicBatchWrapper86 p).rows[108]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row109 : (publicBatchWrapper86 p).rows[109]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row110 : (publicBatchWrapper86 p).rows[110]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row111 : (publicBatchWrapper86 p).rows[111]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row112 : (publicBatchWrapper86 p).rows[112]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row113 : (publicBatchWrapper86 p).rows[113]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row114 : (publicBatchWrapper86 p).rows[114]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row115 : (publicBatchWrapper86 p).rows[115]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row116 : (publicBatchWrapper86 p).rows[116]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row117 : (publicBatchWrapper86 p).rows[117]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row118 : (publicBatchWrapper86 p).rows[118]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row119 : (publicBatchWrapper86 p).rows[119]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row120 : (publicBatchWrapper86 p).rows[120]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row121 : (publicBatchWrapper86 p).rows[121]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row122 : (publicBatchWrapper86 p).rows[122]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row123 : (publicBatchWrapper86 p).rows[123]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row124 : (publicBatchWrapper86 p).rows[124]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row125 : (publicBatchWrapper86 p).rows[125]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row126 : (publicBatchWrapper86 p).rows[126]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row127 : (publicBatchWrapper86 p).rows[127]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row128 : (publicBatchWrapper86 p).rows[128]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row129 : (publicBatchWrapper86 p).rows[129]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row130 : (publicBatchWrapper86 p).rows[130]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row131 : (publicBatchWrapper86 p).rows[131]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row132 : (publicBatchWrapper86 p).rows[132]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row133 : (publicBatchWrapper86 p).rows[133]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row134 : (publicBatchWrapper86 p).rows[134]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row135 : (publicBatchWrapper86 p).rows[135]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row136 : (publicBatchWrapper86 p).rows[136]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row137 : (publicBatchWrapper86 p).rows[137]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row138 : (publicBatchWrapper86 p).rows[138]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row139 : (publicBatchWrapper86 p).rows[139]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row140 : (publicBatchWrapper86 p).rows[140]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row141 : (publicBatchWrapper86 p).rows[141]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row142 : (publicBatchWrapper86 p).rows[142]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row143 : (publicBatchWrapper86 p).rows[143]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row144 : (publicBatchWrapper86 p).rows[144]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row145 : (publicBatchWrapper86 p).rows[145]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row146 : (publicBatchWrapper86 p).rows[146]? = some ⟨.arithmetic 20, [1, (-1)]⟩ := rfl

theorem publicBatchWrapper86_row147 : (publicBatchWrapper86 p).rows[147]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row148 : (publicBatchWrapper86 p).rows[148]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row149 : (publicBatchWrapper86 p).rows[149]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row150 : (publicBatchWrapper86 p).rows[150]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row151 : (publicBatchWrapper86 p).rows[151]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row152 : (publicBatchWrapper86 p).rows[152]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row153 : (publicBatchWrapper86 p).rows[153]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row154 : (publicBatchWrapper86 p).rows[154]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row155 : (publicBatchWrapper86 p).rows[155]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row156 : (publicBatchWrapper86 p).rows[156]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row157 : (publicBatchWrapper86 p).rows[157]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row158 : (publicBatchWrapper86 p).rows[158]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row159 : (publicBatchWrapper86 p).rows[159]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row160 : (publicBatchWrapper86 p).rows[160]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row161 : (publicBatchWrapper86 p).rows[161]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row162 : (publicBatchWrapper86 p).rows[162]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row163 : (publicBatchWrapper86 p).rows[163]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row164 : (publicBatchWrapper86 p).rows[164]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row165 : (publicBatchWrapper86 p).rows[165]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row166 : (publicBatchWrapper86 p).rows[166]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row167 : (publicBatchWrapper86 p).rows[167]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row168 : (publicBatchWrapper86 p).rows[168]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row169 : (publicBatchWrapper86 p).rows[169]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row170 : (publicBatchWrapper86 p).rows[170]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row171 : (publicBatchWrapper86 p).rows[171]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row172 : (publicBatchWrapper86 p).rows[172]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row173 : (publicBatchWrapper86 p).rows[173]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row174 : (publicBatchWrapper86 p).rows[174]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row175 : (publicBatchWrapper86 p).rows[175]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row176 : (publicBatchWrapper86 p).rows[176]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row177 : (publicBatchWrapper86 p).rows[177]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row178 : (publicBatchWrapper86 p).rows[178]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row179 : (publicBatchWrapper86 p).rows[179]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row180 : (publicBatchWrapper86 p).rows[180]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row181 : (publicBatchWrapper86 p).rows[181]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row182 : (publicBatchWrapper86 p).rows[182]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row183 : (publicBatchWrapper86 p).rows[183]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row184 : (publicBatchWrapper86 p).rows[184]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row185 : (publicBatchWrapper86 p).rows[185]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row186 : (publicBatchWrapper86 p).rows[186]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row187 : (publicBatchWrapper86 p).rows[187]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row188 : (publicBatchWrapper86 p).rows[188]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row189 : (publicBatchWrapper86 p).rows[189]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row190 : (publicBatchWrapper86 p).rows[190]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row191 : (publicBatchWrapper86 p).rows[191]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row192 : (publicBatchWrapper86 p).rows[192]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row193 : (publicBatchWrapper86 p).rows[193]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row194 : (publicBatchWrapper86 p).rows[194]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row195 : (publicBatchWrapper86 p).rows[195]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row196 : (publicBatchWrapper86 p).rows[196]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row197 : (publicBatchWrapper86 p).rows[197]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row198 : (publicBatchWrapper86 p).rows[198]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row199 : (publicBatchWrapper86 p).rows[199]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row200 : (publicBatchWrapper86 p).rows[200]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row201 : (publicBatchWrapper86 p).rows[201]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row202 : (publicBatchWrapper86 p).rows[202]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row203 : (publicBatchWrapper86 p).rows[203]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row204 : (publicBatchWrapper86 p).rows[204]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row205 : (publicBatchWrapper86 p).rows[205]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row206 : (publicBatchWrapper86 p).rows[206]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row207 : (publicBatchWrapper86 p).rows[207]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row208 : (publicBatchWrapper86 p).rows[208]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row209 : (publicBatchWrapper86 p).rows[209]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row210 : (publicBatchWrapper86 p).rows[210]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row211 : (publicBatchWrapper86 p).rows[211]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row212 : (publicBatchWrapper86 p).rows[212]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row213 : (publicBatchWrapper86 p).rows[213]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row214 : (publicBatchWrapper86 p).rows[214]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row215 : (publicBatchWrapper86 p).rows[215]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row216 : (publicBatchWrapper86 p).rows[216]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row217 : (publicBatchWrapper86 p).rows[217]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row218 : (publicBatchWrapper86 p).rows[218]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row219 : (publicBatchWrapper86 p).rows[219]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row220 : (publicBatchWrapper86 p).rows[220]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row221 : (publicBatchWrapper86 p).rows[221]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row222 : (publicBatchWrapper86 p).rows[222]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row223 : (publicBatchWrapper86 p).rows[223]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row224 : (publicBatchWrapper86 p).rows[224]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row225 : (publicBatchWrapper86 p).rows[225]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row226 : (publicBatchWrapper86 p).rows[226]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row227 : (publicBatchWrapper86 p).rows[227]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row228 : (publicBatchWrapper86 p).rows[228]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row229 : (publicBatchWrapper86 p).rows[229]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row230 : (publicBatchWrapper86 p).rows[230]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row231 : (publicBatchWrapper86 p).rows[231]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row232 : (publicBatchWrapper86 p).rows[232]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row233 : (publicBatchWrapper86 p).rows[233]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row234 : (publicBatchWrapper86 p).rows[234]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row235 : (publicBatchWrapper86 p).rows[235]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row236 : (publicBatchWrapper86 p).rows[236]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row237 : (publicBatchWrapper86 p).rows[237]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row238 : (publicBatchWrapper86 p).rows[238]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row239 : (publicBatchWrapper86 p).rows[239]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row240 : (publicBatchWrapper86 p).rows[240]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row241 : (publicBatchWrapper86 p).rows[241]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row242 : (publicBatchWrapper86 p).rows[242]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row243 : (publicBatchWrapper86 p).rows[243]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row244 : (publicBatchWrapper86 p).rows[244]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row245 : (publicBatchWrapper86 p).rows[245]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row246 : (publicBatchWrapper86 p).rows[246]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row247 : (publicBatchWrapper86 p).rows[247]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row248 : (publicBatchWrapper86 p).rows[248]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row249 : (publicBatchWrapper86 p).rows[249]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row250 : (publicBatchWrapper86 p).rows[250]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row251 : (publicBatchWrapper86 p).rows[251]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row252 : (publicBatchWrapper86 p).rows[252]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row253 : (publicBatchWrapper86 p).rows[253]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row254 : (publicBatchWrapper86 p).rows[254]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row255 : (publicBatchWrapper86 p).rows[255]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row256 : (publicBatchWrapper86 p).rows[256]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row257 : (publicBatchWrapper86 p).rows[257]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row258 : (publicBatchWrapper86 p).rows[258]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row259 : (publicBatchWrapper86 p).rows[259]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row260 : (publicBatchWrapper86 p).rows[260]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row261 : (publicBatchWrapper86 p).rows[261]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row262 : (publicBatchWrapper86 p).rows[262]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row263 : (publicBatchWrapper86 p).rows[263]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row264 : (publicBatchWrapper86 p).rows[264]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row265 : (publicBatchWrapper86 p).rows[265]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row266 : (publicBatchWrapper86 p).rows[266]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row267 : (publicBatchWrapper86 p).rows[267]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row268 : (publicBatchWrapper86 p).rows[268]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row269 : (publicBatchWrapper86 p).rows[269]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row270 : (publicBatchWrapper86 p).rows[270]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row271 : (publicBatchWrapper86 p).rows[271]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row272 : (publicBatchWrapper86 p).rows[272]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row273 : (publicBatchWrapper86 p).rows[273]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row274 : (publicBatchWrapper86 p).rows[274]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row275 : (publicBatchWrapper86 p).rows[275]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row276 : (publicBatchWrapper86 p).rows[276]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row277 : (publicBatchWrapper86 p).rows[277]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row278 : (publicBatchWrapper86 p).rows[278]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row279 : (publicBatchWrapper86 p).rows[279]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row280 : (publicBatchWrapper86 p).rows[280]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row281 : (publicBatchWrapper86 p).rows[281]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row282 : (publicBatchWrapper86 p).rows[282]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row283 : (publicBatchWrapper86 p).rows[283]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row284 : (publicBatchWrapper86 p).rows[284]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row285 : (publicBatchWrapper86 p).rows[285]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row286 : (publicBatchWrapper86 p).rows[286]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row287 : (publicBatchWrapper86 p).rows[287]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row288 : (publicBatchWrapper86 p).rows[288]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row289 : (publicBatchWrapper86 p).rows[289]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row290 : (publicBatchWrapper86 p).rows[290]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row291 : (publicBatchWrapper86 p).rows[291]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row292 : (publicBatchWrapper86 p).rows[292]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row293 : (publicBatchWrapper86 p).rows[293]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row294 : (publicBatchWrapper86 p).rows[294]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row295 : (publicBatchWrapper86 p).rows[295]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row296 : (publicBatchWrapper86 p).rows[296]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row297 : (publicBatchWrapper86 p).rows[297]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row298 : (publicBatchWrapper86 p).rows[298]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row299 : (publicBatchWrapper86 p).rows[299]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row300 : (publicBatchWrapper86 p).rows[300]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row301 : (publicBatchWrapper86 p).rows[301]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row302 : (publicBatchWrapper86 p).rows[302]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row303 : (publicBatchWrapper86 p).rows[303]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row304 : (publicBatchWrapper86 p).rows[304]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row305 : (publicBatchWrapper86 p).rows[305]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row306 : (publicBatchWrapper86 p).rows[306]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row307 : (publicBatchWrapper86 p).rows[307]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row308 : (publicBatchWrapper86 p).rows[308]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row309 : (publicBatchWrapper86 p).rows[309]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row310 : (publicBatchWrapper86 p).rows[310]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row311 : (publicBatchWrapper86 p).rows[311]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row312 : (publicBatchWrapper86 p).rows[312]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row313 : (publicBatchWrapper86 p).rows[313]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row314 : (publicBatchWrapper86 p).rows[314]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row315 : (publicBatchWrapper86 p).rows[315]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row316 : (publicBatchWrapper86 p).rows[316]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row317 : (publicBatchWrapper86 p).rows[317]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row318 : (publicBatchWrapper86 p).rows[318]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row319 : (publicBatchWrapper86 p).rows[319]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row320 : (publicBatchWrapper86 p).rows[320]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row321 : (publicBatchWrapper86 p).rows[321]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row322 : (publicBatchWrapper86 p).rows[322]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row323 : (publicBatchWrapper86 p).rows[323]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row324 : (publicBatchWrapper86 p).rows[324]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row325 : (publicBatchWrapper86 p).rows[325]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row326 : (publicBatchWrapper86 p).rows[326]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row327 : (publicBatchWrapper86 p).rows[327]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row328 : (publicBatchWrapper86 p).rows[328]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row329 : (publicBatchWrapper86 p).rows[329]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row330 : (publicBatchWrapper86 p).rows[330]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row331 : (publicBatchWrapper86 p).rows[331]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row332 : (publicBatchWrapper86 p).rows[332]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row333 : (publicBatchWrapper86 p).rows[333]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row334 : (publicBatchWrapper86 p).rows[334]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row335 : (publicBatchWrapper86 p).rows[335]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row336 : (publicBatchWrapper86 p).rows[336]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row337 : (publicBatchWrapper86 p).rows[337]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row338 : (publicBatchWrapper86 p).rows[338]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row339 : (publicBatchWrapper86 p).rows[339]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row340 : (publicBatchWrapper86 p).rows[340]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row341 : (publicBatchWrapper86 p).rows[341]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row342 : (publicBatchWrapper86 p).rows[342]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row343 : (publicBatchWrapper86 p).rows[343]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row344 : (publicBatchWrapper86 p).rows[344]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row345 : (publicBatchWrapper86 p).rows[345]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row346 : (publicBatchWrapper86 p).rows[346]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row347 : (publicBatchWrapper86 p).rows[347]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row348 : (publicBatchWrapper86 p).rows[348]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row349 : (publicBatchWrapper86 p).rows[349]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row350 : (publicBatchWrapper86 p).rows[350]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row351 : (publicBatchWrapper86 p).rows[351]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row352 : (publicBatchWrapper86 p).rows[352]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row353 : (publicBatchWrapper86 p).rows[353]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row354 : (publicBatchWrapper86 p).rows[354]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row355 : (publicBatchWrapper86 p).rows[355]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row356 : (publicBatchWrapper86 p).rows[356]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row357 : (publicBatchWrapper86 p).rows[357]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row358 : (publicBatchWrapper86 p).rows[358]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row359 : (publicBatchWrapper86 p).rows[359]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row360 : (publicBatchWrapper86 p).rows[360]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row361 : (publicBatchWrapper86 p).rows[361]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row362 : (publicBatchWrapper86 p).rows[362]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row363 : (publicBatchWrapper86 p).rows[363]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row364 : (publicBatchWrapper86 p).rows[364]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row365 : (publicBatchWrapper86 p).rows[365]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row366 : (publicBatchWrapper86 p).rows[366]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row367 : (publicBatchWrapper86 p).rows[367]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row368 : (publicBatchWrapper86 p).rows[368]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row369 : (publicBatchWrapper86 p).rows[369]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row370 : (publicBatchWrapper86 p).rows[370]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row371 : (publicBatchWrapper86 p).rows[371]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row372 : (publicBatchWrapper86 p).rows[372]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row373 : (publicBatchWrapper86 p).rows[373]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row374 : (publicBatchWrapper86 p).rows[374]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row375 : (publicBatchWrapper86 p).rows[375]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row376 : (publicBatchWrapper86 p).rows[376]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row377 : (publicBatchWrapper86 p).rows[377]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row378 : (publicBatchWrapper86 p).rows[378]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row379 : (publicBatchWrapper86 p).rows[379]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row380 : (publicBatchWrapper86 p).rows[380]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row381 : (publicBatchWrapper86 p).rows[381]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row382 : (publicBatchWrapper86 p).rows[382]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row383 : (publicBatchWrapper86 p).rows[383]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row384 : (publicBatchWrapper86 p).rows[384]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row385 : (publicBatchWrapper86 p).rows[385]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row386 : (publicBatchWrapper86 p).rows[386]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row387 : (publicBatchWrapper86 p).rows[387]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row388 : (publicBatchWrapper86 p).rows[388]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row389 : (publicBatchWrapper86 p).rows[389]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row390 : (publicBatchWrapper86 p).rows[390]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row391 : (publicBatchWrapper86 p).rows[391]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row392 : (publicBatchWrapper86 p).rows[392]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row393 : (publicBatchWrapper86 p).rows[393]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row394 : (publicBatchWrapper86 p).rows[394]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row395 : (publicBatchWrapper86 p).rows[395]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row396 : (publicBatchWrapper86 p).rows[396]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row397 : (publicBatchWrapper86 p).rows[397]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row398 : (publicBatchWrapper86 p).rows[398]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row399 : (publicBatchWrapper86 p).rows[399]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row400 : (publicBatchWrapper86 p).rows[400]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row401 : (publicBatchWrapper86 p).rows[401]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row402 : (publicBatchWrapper86 p).rows[402]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row403 : (publicBatchWrapper86 p).rows[403]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row404 : (publicBatchWrapper86 p).rows[404]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row405 : (publicBatchWrapper86 p).rows[405]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row406 : (publicBatchWrapper86 p).rows[406]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row407 : (publicBatchWrapper86 p).rows[407]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row408 : (publicBatchWrapper86 p).rows[408]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row409 : (publicBatchWrapper86 p).rows[409]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row410 : (publicBatchWrapper86 p).rows[410]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row411 : (publicBatchWrapper86 p).rows[411]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row412 : (publicBatchWrapper86 p).rows[412]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row413 : (publicBatchWrapper86 p).rows[413]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row414 : (publicBatchWrapper86 p).rows[414]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row415 : (publicBatchWrapper86 p).rows[415]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row416 : (publicBatchWrapper86 p).rows[416]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row417 : (publicBatchWrapper86 p).rows[417]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row418 : (publicBatchWrapper86 p).rows[418]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row419 : (publicBatchWrapper86 p).rows[419]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row420 : (publicBatchWrapper86 p).rows[420]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row421 : (publicBatchWrapper86 p).rows[421]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row422 : (publicBatchWrapper86 p).rows[422]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row423 : (publicBatchWrapper86 p).rows[423]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row424 : (publicBatchWrapper86 p).rows[424]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row425 : (publicBatchWrapper86 p).rows[425]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row426 : (publicBatchWrapper86 p).rows[426]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row427 : (publicBatchWrapper86 p).rows[427]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row428 : (publicBatchWrapper86 p).rows[428]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row429 : (publicBatchWrapper86 p).rows[429]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row430 : (publicBatchWrapper86 p).rows[430]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row431 : (publicBatchWrapper86 p).rows[431]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row432 : (publicBatchWrapper86 p).rows[432]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row433 : (publicBatchWrapper86 p).rows[433]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row434 : (publicBatchWrapper86 p).rows[434]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row435 : (publicBatchWrapper86 p).rows[435]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row436 : (publicBatchWrapper86 p).rows[436]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row437 : (publicBatchWrapper86 p).rows[437]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row438 : (publicBatchWrapper86 p).rows[438]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row439 : (publicBatchWrapper86 p).rows[439]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row440 : (publicBatchWrapper86 p).rows[440]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row441 : (publicBatchWrapper86 p).rows[441]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row442 : (publicBatchWrapper86 p).rows[442]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row443 : (publicBatchWrapper86 p).rows[443]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row444 : (publicBatchWrapper86 p).rows[444]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row445 : (publicBatchWrapper86 p).rows[445]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row446 : (publicBatchWrapper86 p).rows[446]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row447 : (publicBatchWrapper86 p).rows[447]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row448 : (publicBatchWrapper86 p).rows[448]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row449 : (publicBatchWrapper86 p).rows[449]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row450 : (publicBatchWrapper86 p).rows[450]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row451 : (publicBatchWrapper86 p).rows[451]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row452 : (publicBatchWrapper86 p).rows[452]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row453 : (publicBatchWrapper86 p).rows[453]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row454 : (publicBatchWrapper86 p).rows[454]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row455 : (publicBatchWrapper86 p).rows[455]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row456 : (publicBatchWrapper86 p).rows[456]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row457 : (publicBatchWrapper86 p).rows[457]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row458 : (publicBatchWrapper86 p).rows[458]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row459 : (publicBatchWrapper86 p).rows[459]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row460 : (publicBatchWrapper86 p).rows[460]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row461 : (publicBatchWrapper86 p).rows[461]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row462 : (publicBatchWrapper86 p).rows[462]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row463 : (publicBatchWrapper86 p).rows[463]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row464 : (publicBatchWrapper86 p).rows[464]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row465 : (publicBatchWrapper86 p).rows[465]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row466 : (publicBatchWrapper86 p).rows[466]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row467 : (publicBatchWrapper86 p).rows[467]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row468 : (publicBatchWrapper86 p).rows[468]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row469 : (publicBatchWrapper86 p).rows[469]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row470 : (publicBatchWrapper86 p).rows[470]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row471 : (publicBatchWrapper86 p).rows[471]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row472 : (publicBatchWrapper86 p).rows[472]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row473 : (publicBatchWrapper86 p).rows[473]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row474 : (publicBatchWrapper86 p).rows[474]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row475 : (publicBatchWrapper86 p).rows[475]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row476 : (publicBatchWrapper86 p).rows[476]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row477 : (publicBatchWrapper86 p).rows[477]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row478 : (publicBatchWrapper86 p).rows[478]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row479 : (publicBatchWrapper86 p).rows[479]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row480 : (publicBatchWrapper86 p).rows[480]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row481 : (publicBatchWrapper86 p).rows[481]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row482 : (publicBatchWrapper86 p).rows[482]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row483 : (publicBatchWrapper86 p).rows[483]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row484 : (publicBatchWrapper86 p).rows[484]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row485 : (publicBatchWrapper86 p).rows[485]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row486 : (publicBatchWrapper86 p).rows[486]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row487 : (publicBatchWrapper86 p).rows[487]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row488 : (publicBatchWrapper86 p).rows[488]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row489 : (publicBatchWrapper86 p).rows[489]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row490 : (publicBatchWrapper86 p).rows[490]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row491 : (publicBatchWrapper86 p).rows[491]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row492 : (publicBatchWrapper86 p).rows[492]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row493 : (publicBatchWrapper86 p).rows[493]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row494 : (publicBatchWrapper86 p).rows[494]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row495 : (publicBatchWrapper86 p).rows[495]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row496 : (publicBatchWrapper86 p).rows[496]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row497 : (publicBatchWrapper86 p).rows[497]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row498 : (publicBatchWrapper86 p).rows[498]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row499 : (publicBatchWrapper86 p).rows[499]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row500 : (publicBatchWrapper86 p).rows[500]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row501 : (publicBatchWrapper86 p).rows[501]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row502 : (publicBatchWrapper86 p).rows[502]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row503 : (publicBatchWrapper86 p).rows[503]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row504 : (publicBatchWrapper86 p).rows[504]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row505 : (publicBatchWrapper86 p).rows[505]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row506 : (publicBatchWrapper86 p).rows[506]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row507 : (publicBatchWrapper86 p).rows[507]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row508 : (publicBatchWrapper86 p).rows[508]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row509 : (publicBatchWrapper86 p).rows[509]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row510 : (publicBatchWrapper86 p).rows[510]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row511 : (publicBatchWrapper86 p).rows[511]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row512 : (publicBatchWrapper86 p).rows[512]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row513 : (publicBatchWrapper86 p).rows[513]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row514 : (publicBatchWrapper86 p).rows[514]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row515 : (publicBatchWrapper86 p).rows[515]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row516 : (publicBatchWrapper86 p).rows[516]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row517 : (publicBatchWrapper86 p).rows[517]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row518 : (publicBatchWrapper86 p).rows[518]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row519 : (publicBatchWrapper86 p).rows[519]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row520 : (publicBatchWrapper86 p).rows[520]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row521 : (publicBatchWrapper86 p).rows[521]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row522 : (publicBatchWrapper86 p).rows[522]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row523 : (publicBatchWrapper86 p).rows[523]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row524 : (publicBatchWrapper86 p).rows[524]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row525 : (publicBatchWrapper86 p).rows[525]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row526 : (publicBatchWrapper86 p).rows[526]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row527 : (publicBatchWrapper86 p).rows[527]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row528 : (publicBatchWrapper86 p).rows[528]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row529 : (publicBatchWrapper86 p).rows[529]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row530 : (publicBatchWrapper86 p).rows[530]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row531 : (publicBatchWrapper86 p).rows[531]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row532 : (publicBatchWrapper86 p).rows[532]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row533 : (publicBatchWrapper86 p).rows[533]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row534 : (publicBatchWrapper86 p).rows[534]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row535 : (publicBatchWrapper86 p).rows[535]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row536 : (publicBatchWrapper86 p).rows[536]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row537 : (publicBatchWrapper86 p).rows[537]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row538 : (publicBatchWrapper86 p).rows[538]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row539 : (publicBatchWrapper86 p).rows[539]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row540 : (publicBatchWrapper86 p).rows[540]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row541 : (publicBatchWrapper86 p).rows[541]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row542 : (publicBatchWrapper86 p).rows[542]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row543 : (publicBatchWrapper86 p).rows[543]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row544 : (publicBatchWrapper86 p).rows[544]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row545 : (publicBatchWrapper86 p).rows[545]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row546 : (publicBatchWrapper86 p).rows[546]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row547 : (publicBatchWrapper86 p).rows[547]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row548 : (publicBatchWrapper86 p).rows[548]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row549 : (publicBatchWrapper86 p).rows[549]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row550 : (publicBatchWrapper86 p).rows[550]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row551 : (publicBatchWrapper86 p).rows[551]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row552 : (publicBatchWrapper86 p).rows[552]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row553 : (publicBatchWrapper86 p).rows[553]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row554 : (publicBatchWrapper86 p).rows[554]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row555 : (publicBatchWrapper86 p).rows[555]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row556 : (publicBatchWrapper86 p).rows[556]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row557 : (publicBatchWrapper86 p).rows[557]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row558 : (publicBatchWrapper86 p).rows[558]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row559 : (publicBatchWrapper86 p).rows[559]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row560 : (publicBatchWrapper86 p).rows[560]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row561 : (publicBatchWrapper86 p).rows[561]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row562 : (publicBatchWrapper86 p).rows[562]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row563 : (publicBatchWrapper86 p).rows[563]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row564 : (publicBatchWrapper86 p).rows[564]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row565 : (publicBatchWrapper86 p).rows[565]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row566 : (publicBatchWrapper86 p).rows[566]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row567 : (publicBatchWrapper86 p).rows[567]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row568 : (publicBatchWrapper86 p).rows[568]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row569 : (publicBatchWrapper86 p).rows[569]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row570 : (publicBatchWrapper86 p).rows[570]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row571 : (publicBatchWrapper86 p).rows[571]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row572 : (publicBatchWrapper86 p).rows[572]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row573 : (publicBatchWrapper86 p).rows[573]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row574 : (publicBatchWrapper86 p).rows[574]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row575 : (publicBatchWrapper86 p).rows[575]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row576 : (publicBatchWrapper86 p).rows[576]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row577 : (publicBatchWrapper86 p).rows[577]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row578 : (publicBatchWrapper86 p).rows[578]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row579 : (publicBatchWrapper86 p).rows[579]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row580 : (publicBatchWrapper86 p).rows[580]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row581 : (publicBatchWrapper86 p).rows[581]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row582 : (publicBatchWrapper86 p).rows[582]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row583 : (publicBatchWrapper86 p).rows[583]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row584 : (publicBatchWrapper86 p).rows[584]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row585 : (publicBatchWrapper86 p).rows[585]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row586 : (publicBatchWrapper86 p).rows[586]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row587 : (publicBatchWrapper86 p).rows[587]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row588 : (publicBatchWrapper86 p).rows[588]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row589 : (publicBatchWrapper86 p).rows[589]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row590 : (publicBatchWrapper86 p).rows[590]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row591 : (publicBatchWrapper86 p).rows[591]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row592 : (publicBatchWrapper86 p).rows[592]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row593 : (publicBatchWrapper86 p).rows[593]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row594 : (publicBatchWrapper86 p).rows[594]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row595 : (publicBatchWrapper86 p).rows[595]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row596 : (publicBatchWrapper86 p).rows[596]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row597 : (publicBatchWrapper86 p).rows[597]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row598 : (publicBatchWrapper86 p).rows[598]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row599 : (publicBatchWrapper86 p).rows[599]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row600 : (publicBatchWrapper86 p).rows[600]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row601 : (publicBatchWrapper86 p).rows[601]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row602 : (publicBatchWrapper86 p).rows[602]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row603 : (publicBatchWrapper86 p).rows[603]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row604 : (publicBatchWrapper86 p).rows[604]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row605 : (publicBatchWrapper86 p).rows[605]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row606 : (publicBatchWrapper86 p).rows[606]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row607 : (publicBatchWrapper86 p).rows[607]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row608 : (publicBatchWrapper86 p).rows[608]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row609 : (publicBatchWrapper86 p).rows[609]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row610 : (publicBatchWrapper86 p).rows[610]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row611 : (publicBatchWrapper86 p).rows[611]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row612 : (publicBatchWrapper86 p).rows[612]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row613 : (publicBatchWrapper86 p).rows[613]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row614 : (publicBatchWrapper86 p).rows[614]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row615 : (publicBatchWrapper86 p).rows[615]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row616 : (publicBatchWrapper86 p).rows[616]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row617 : (publicBatchWrapper86 p).rows[617]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row618 : (publicBatchWrapper86 p).rows[618]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row619 : (publicBatchWrapper86 p).rows[619]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row620 : (publicBatchWrapper86 p).rows[620]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row621 : (publicBatchWrapper86 p).rows[621]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row622 : (publicBatchWrapper86 p).rows[622]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row623 : (publicBatchWrapper86 p).rows[623]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row624 : (publicBatchWrapper86 p).rows[624]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row625 : (publicBatchWrapper86 p).rows[625]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row626 : (publicBatchWrapper86 p).rows[626]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row627 : (publicBatchWrapper86 p).rows[627]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row628 : (publicBatchWrapper86 p).rows[628]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row629 : (publicBatchWrapper86 p).rows[629]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row630 : (publicBatchWrapper86 p).rows[630]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row631 : (publicBatchWrapper86 p).rows[631]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row632 : (publicBatchWrapper86 p).rows[632]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row633 : (publicBatchWrapper86 p).rows[633]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row634 : (publicBatchWrapper86 p).rows[634]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row635 : (publicBatchWrapper86 p).rows[635]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row636 : (publicBatchWrapper86 p).rows[636]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row637 : (publicBatchWrapper86 p).rows[637]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row638 : (publicBatchWrapper86 p).rows[638]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row639 : (publicBatchWrapper86 p).rows[639]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row640 : (publicBatchWrapper86 p).rows[640]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row641 : (publicBatchWrapper86 p).rows[641]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row642 : (publicBatchWrapper86 p).rows[642]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row643 : (publicBatchWrapper86 p).rows[643]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row644 : (publicBatchWrapper86 p).rows[644]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row645 : (publicBatchWrapper86 p).rows[645]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row646 : (publicBatchWrapper86 p).rows[646]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row647 : (publicBatchWrapper86 p).rows[647]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row648 : (publicBatchWrapper86 p).rows[648]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row649 : (publicBatchWrapper86 p).rows[649]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row650 : (publicBatchWrapper86 p).rows[650]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row651 : (publicBatchWrapper86 p).rows[651]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row652 : (publicBatchWrapper86 p).rows[652]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row653 : (publicBatchWrapper86 p).rows[653]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row654 : (publicBatchWrapper86 p).rows[654]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row655 : (publicBatchWrapper86 p).rows[655]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row656 : (publicBatchWrapper86 p).rows[656]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row657 : (publicBatchWrapper86 p).rows[657]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row658 : (publicBatchWrapper86 p).rows[658]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row659 : (publicBatchWrapper86 p).rows[659]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row660 : (publicBatchWrapper86 p).rows[660]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row661 : (publicBatchWrapper86 p).rows[661]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row662 : (publicBatchWrapper86 p).rows[662]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row663 : (publicBatchWrapper86 p).rows[663]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row664 : (publicBatchWrapper86 p).rows[664]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row665 : (publicBatchWrapper86 p).rows[665]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row666 : (publicBatchWrapper86 p).rows[666]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row667 : (publicBatchWrapper86 p).rows[667]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row668 : (publicBatchWrapper86 p).rows[668]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row669 : (publicBatchWrapper86 p).rows[669]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row670 : (publicBatchWrapper86 p).rows[670]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row671 : (publicBatchWrapper86 p).rows[671]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row672 : (publicBatchWrapper86 p).rows[672]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row673 : (publicBatchWrapper86 p).rows[673]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row674 : (publicBatchWrapper86 p).rows[674]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row675 : (publicBatchWrapper86 p).rows[675]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row676 : (publicBatchWrapper86 p).rows[676]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row677 : (publicBatchWrapper86 p).rows[677]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row678 : (publicBatchWrapper86 p).rows[678]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row679 : (publicBatchWrapper86 p).rows[679]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row680 : (publicBatchWrapper86 p).rows[680]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row681 : (publicBatchWrapper86 p).rows[681]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row682 : (publicBatchWrapper86 p).rows[682]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row683 : (publicBatchWrapper86 p).rows[683]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row684 : (publicBatchWrapper86 p).rows[684]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row685 : (publicBatchWrapper86 p).rows[685]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row686 : (publicBatchWrapper86 p).rows[686]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row687 : (publicBatchWrapper86 p).rows[687]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row688 : (publicBatchWrapper86 p).rows[688]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row689 : (publicBatchWrapper86 p).rows[689]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row690 : (publicBatchWrapper86 p).rows[690]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row691 : (publicBatchWrapper86 p).rows[691]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row692 : (publicBatchWrapper86 p).rows[692]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row693 : (publicBatchWrapper86 p).rows[693]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row694 : (publicBatchWrapper86 p).rows[694]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row695 : (publicBatchWrapper86 p).rows[695]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row696 : (publicBatchWrapper86 p).rows[696]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row697 : (publicBatchWrapper86 p).rows[697]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row698 : (publicBatchWrapper86 p).rows[698]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row699 : (publicBatchWrapper86 p).rows[699]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row700 : (publicBatchWrapper86 p).rows[700]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row701 : (publicBatchWrapper86 p).rows[701]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row702 : (publicBatchWrapper86 p).rows[702]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row703 : (publicBatchWrapper86 p).rows[703]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row704 : (publicBatchWrapper86 p).rows[704]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row705 : (publicBatchWrapper86 p).rows[705]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row706 : (publicBatchWrapper86 p).rows[706]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row707 : (publicBatchWrapper86 p).rows[707]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row708 : (publicBatchWrapper86 p).rows[708]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row709 : (publicBatchWrapper86 p).rows[709]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row710 : (publicBatchWrapper86 p).rows[710]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row711 : (publicBatchWrapper86 p).rows[711]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row712 : (publicBatchWrapper86 p).rows[712]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row713 : (publicBatchWrapper86 p).rows[713]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row714 : (publicBatchWrapper86 p).rows[714]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row715 : (publicBatchWrapper86 p).rows[715]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row716 : (publicBatchWrapper86 p).rows[716]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row717 : (publicBatchWrapper86 p).rows[717]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row718 : (publicBatchWrapper86 p).rows[718]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row719 : (publicBatchWrapper86 p).rows[719]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row720 : (publicBatchWrapper86 p).rows[720]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row721 : (publicBatchWrapper86 p).rows[721]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row722 : (publicBatchWrapper86 p).rows[722]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row723 : (publicBatchWrapper86 p).rows[723]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row724 : (publicBatchWrapper86 p).rows[724]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row725 : (publicBatchWrapper86 p).rows[725]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row726 : (publicBatchWrapper86 p).rows[726]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row727 : (publicBatchWrapper86 p).rows[727]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row728 : (publicBatchWrapper86 p).rows[728]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row729 : (publicBatchWrapper86 p).rows[729]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row730 : (publicBatchWrapper86 p).rows[730]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row731 : (publicBatchWrapper86 p).rows[731]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row732 : (publicBatchWrapper86 p).rows[732]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row733 : (publicBatchWrapper86 p).rows[733]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row734 : (publicBatchWrapper86 p).rows[734]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row735 : (publicBatchWrapper86 p).rows[735]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row736 : (publicBatchWrapper86 p).rows[736]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row737 : (publicBatchWrapper86 p).rows[737]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row738 : (publicBatchWrapper86 p).rows[738]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row739 : (publicBatchWrapper86 p).rows[739]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row740 : (publicBatchWrapper86 p).rows[740]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row741 : (publicBatchWrapper86 p).rows[741]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row742 : (publicBatchWrapper86 p).rows[742]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row743 : (publicBatchWrapper86 p).rows[743]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row744 : (publicBatchWrapper86 p).rows[744]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row745 : (publicBatchWrapper86 p).rows[745]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row746 : (publicBatchWrapper86 p).rows[746]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row747 : (publicBatchWrapper86 p).rows[747]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row748 : (publicBatchWrapper86 p).rows[748]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row749 : (publicBatchWrapper86 p).rows[749]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row750 : (publicBatchWrapper86 p).rows[750]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row751 : (publicBatchWrapper86 p).rows[751]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row752 : (publicBatchWrapper86 p).rows[752]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row753 : (publicBatchWrapper86 p).rows[753]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row754 : (publicBatchWrapper86 p).rows[754]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row755 : (publicBatchWrapper86 p).rows[755]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row756 : (publicBatchWrapper86 p).rows[756]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row757 : (publicBatchWrapper86 p).rows[757]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row758 : (publicBatchWrapper86 p).rows[758]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row759 : (publicBatchWrapper86 p).rows[759]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row760 : (publicBatchWrapper86 p).rows[760]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row761 : (publicBatchWrapper86 p).rows[761]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row762 : (publicBatchWrapper86 p).rows[762]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row763 : (publicBatchWrapper86 p).rows[763]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row764 : (publicBatchWrapper86 p).rows[764]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row765 : (publicBatchWrapper86 p).rows[765]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row766 : (publicBatchWrapper86 p).rows[766]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row767 : (publicBatchWrapper86 p).rows[767]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row768 : (publicBatchWrapper86 p).rows[768]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row769 : (publicBatchWrapper86 p).rows[769]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row770 : (publicBatchWrapper86 p).rows[770]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

theorem publicBatchWrapper86_row771 : (publicBatchWrapper86 p).rows[771]? = some ⟨.arithmetic 20, [1, 0]⟩ := rfl

end Plonky2Spec.Generated
