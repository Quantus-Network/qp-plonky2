import Plonky2Bridge.Generated.PublicWrapper86.Read

namespace Plonky2Bridge.PublicWrapper86

open Plonky2Spec (band bnot Digest4)
open Plonky2Spec.Wiring
open Plonky2Spec.Generated
open Plonky2Spec.Poseidon2 (St)
open WormholeSpec (Digest Felt PrivateBatchOutput PublicBatchOutput ExitSlot RandomOracle RPublicBatch
  RPrivateBatch RPublicBatch_totalExitSlots isDummyInner)

variable {p : ℕ} [Fact p.Prime]

set_option maxRecDepth 200000
set_option maxHeartbeats 0

theorem dummyWireEq_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 2 27) = (row a 0).isDummy := by
  rw [(publicBatchWrapper86_f92 a h), (publicBatchWrapper86_f90 a h), (publicBatchWrapper86_f91 a h)]; rfl


theorem dummyAt_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 0) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f86 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f87 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f88 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f89 a h); rw [kzero] at e; exact e


theorem assetAt_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 0).isDummy * ((row a 0).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 35) = bnot (row a 0).isDummy := by rw [(publicBatchWrapper86_f93 a h), dummyWireEq_0 a h]
  show bnot (row a 0).isDummy * (a (.virt 1) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f774 a h), ← (publicBatchWrapper86_f775 a h), (publicBatchWrapper86_f776 a h), kzero]


theorem feeAt_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 0).isDummy * ((row a 0).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 35) = bnot (row a 0).isDummy := by rw [(publicBatchWrapper86_f93 a h), dummyWireEq_0 a h]
  show bnot (row a 0).isDummy * (a (.virt 2) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f777 a h), ← (publicBatchWrapper86_f778 a h), (publicBatchWrapper86_f779 a h), kzero]


theorem blockAt_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 0).isDummy * ((row a 0).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 35) = bnot (row a 0).isDummy := by rw [(publicBatchWrapper86_f93 a h), dummyWireEq_0 a h]
  intro j; fin_cases j
  · show bnot (row a 0).isDummy * (a (.virt 3) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f780 a h), ← (publicBatchWrapper86_f781 a h), (publicBatchWrapper86_f782 a h), kzero]
  · show bnot (row a 0).isDummy * (a (.virt 4) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f783 a h), ← (publicBatchWrapper86_f784 a h), (publicBatchWrapper86_f785 a h), kzero]
  · show bnot (row a 0).isDummy * (a (.virt 5) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f786 a h), ← (publicBatchWrapper86_f787 a h), (publicBatchWrapper86_f788 a h), kzero]
  · show bnot (row a 0).isDummy * (a (.virt 6) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f789 a h), ← (publicBatchWrapper86_f790 a h), (publicBatchWrapper86_f791 a h), kzero]


theorem numberAt_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 0).isDummy * ((row a 0).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 35) = bnot (row a 0).isDummy := by rw [(publicBatchWrapper86_f93 a h), dummyWireEq_0 a h]
  show bnot (row a 0).isDummy * (a (.virt 7) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f792 a h), ← (publicBatchWrapper86_f793 a h), (publicBatchWrapper86_f794 a h), kzero]


theorem countAt_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 0).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 0)).val = 32
  rw [(publicBatchWrapper86_f0 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 2 71) = (row a 1).isDummy := by
  rw [(publicBatchWrapper86_f100 a h), (publicBatchWrapper86_f98 a h), (publicBatchWrapper86_f99 a h)]; rfl


theorem dummyAt_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 1) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f94 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f95 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f96 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f97 a h); rw [kzero] at e; exact e


theorem assetAt_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 1).isDummy * ((row a 1).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 71) = bnot (row a 1).isDummy := by rw [(publicBatchWrapper86_f101 a h), dummyWireEq_1 a h]
  show bnot (row a 1).isDummy * (a (.virt 203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f795 a h), ← (publicBatchWrapper86_f796 a h), (publicBatchWrapper86_f797 a h), kzero]


theorem feeAt_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 1).isDummy * ((row a 1).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 71) = bnot (row a 1).isDummy := by rw [(publicBatchWrapper86_f101 a h), dummyWireEq_1 a h]
  show bnot (row a 1).isDummy * (a (.virt 204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f798 a h), ← (publicBatchWrapper86_f799 a h), (publicBatchWrapper86_f800 a h), kzero]


theorem blockAt_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 1).isDummy * ((row a 1).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 71) = bnot (row a 1).isDummy := by rw [(publicBatchWrapper86_f101 a h), dummyWireEq_1 a h]
  intro j; fin_cases j
  · show bnot (row a 1).isDummy * (a (.virt 205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f801 a h), ← (publicBatchWrapper86_f802 a h), (publicBatchWrapper86_f803 a h), kzero]
  · show bnot (row a 1).isDummy * (a (.virt 206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f804 a h), ← (publicBatchWrapper86_f805 a h), (publicBatchWrapper86_f806 a h), kzero]
  · show bnot (row a 1).isDummy * (a (.virt 207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f807 a h), ← (publicBatchWrapper86_f808 a h), (publicBatchWrapper86_f809 a h), kzero]
  · show bnot (row a 1).isDummy * (a (.virt 208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f810 a h), ← (publicBatchWrapper86_f811 a h), (publicBatchWrapper86_f812 a h), kzero]


theorem numberAt_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 1).isDummy * ((row a 1).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 1 71) = bnot (row a 1).isDummy := by rw [(publicBatchWrapper86_f101 a h), dummyWireEq_1 a h]
  show bnot (row a 1).isDummy * (a (.virt 209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f813 a h), ← (publicBatchWrapper86_f814 a h), (publicBatchWrapper86_f815 a h), kzero]


theorem countAt_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 1).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 202)).val = 32
  rw [(publicBatchWrapper86_f1 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 4 35) = (row a 2).isDummy := by
  rw [(publicBatchWrapper86_f108 a h), (publicBatchWrapper86_f106 a h), (publicBatchWrapper86_f107 a h)]; rfl


theorem dummyAt_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 2) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f102 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f103 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f104 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f105 a h); rw [kzero] at e; exact e


theorem assetAt_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 2).isDummy * ((row a 2).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 27) = bnot (row a 2).isDummy := by rw [(publicBatchWrapper86_f109 a h), dummyWireEq_2 a h]
  show bnot (row a 2).isDummy * (a (.virt 403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f816 a h), ← (publicBatchWrapper86_f817 a h), (publicBatchWrapper86_f818 a h), kzero]


theorem feeAt_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 2).isDummy * ((row a 2).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 27) = bnot (row a 2).isDummy := by rw [(publicBatchWrapper86_f109 a h), dummyWireEq_2 a h]
  show bnot (row a 2).isDummy * (a (.virt 404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f819 a h), ← (publicBatchWrapper86_f820 a h), (publicBatchWrapper86_f821 a h), kzero]


theorem blockAt_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 2).isDummy * ((row a 2).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 27) = bnot (row a 2).isDummy := by rw [(publicBatchWrapper86_f109 a h), dummyWireEq_2 a h]
  intro j; fin_cases j
  · show bnot (row a 2).isDummy * (a (.virt 405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f822 a h), ← (publicBatchWrapper86_f823 a h), (publicBatchWrapper86_f824 a h), kzero]
  · show bnot (row a 2).isDummy * (a (.virt 406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f825 a h), ← (publicBatchWrapper86_f826 a h), (publicBatchWrapper86_f827 a h), kzero]
  · show bnot (row a 2).isDummy * (a (.virt 407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f828 a h), ← (publicBatchWrapper86_f829 a h), (publicBatchWrapper86_f830 a h), kzero]
  · show bnot (row a 2).isDummy * (a (.virt 408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f831 a h), ← (publicBatchWrapper86_f832 a h), (publicBatchWrapper86_f833 a h), kzero]


theorem numberAt_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 2).isDummy * ((row a 2).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 27) = bnot (row a 2).isDummy := by rw [(publicBatchWrapper86_f109 a h), dummyWireEq_2 a h]
  show bnot (row a 2).isDummy * (a (.virt 409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f834 a h), ← (publicBatchWrapper86_f835 a h), (publicBatchWrapper86_f836 a h), kzero]


theorem countAt_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 2).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 402)).val = 32
  rw [(publicBatchWrapper86_f2 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 4 79) = (row a 3).isDummy := by
  rw [(publicBatchWrapper86_f116 a h), (publicBatchWrapper86_f114 a h), (publicBatchWrapper86_f115 a h)]; rfl


theorem dummyAt_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 3) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f110 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f111 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f112 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f113 a h); rw [kzero] at e; exact e


theorem assetAt_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 3).isDummy * ((row a 3).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 63) = bnot (row a 3).isDummy := by rw [(publicBatchWrapper86_f117 a h), dummyWireEq_3 a h]
  show bnot (row a 3).isDummy * (a (.virt 603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f837 a h), ← (publicBatchWrapper86_f838 a h), (publicBatchWrapper86_f839 a h), kzero]


theorem feeAt_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 3).isDummy * ((row a 3).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 63) = bnot (row a 3).isDummy := by rw [(publicBatchWrapper86_f117 a h), dummyWireEq_3 a h]
  show bnot (row a 3).isDummy * (a (.virt 604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f840 a h), ← (publicBatchWrapper86_f841 a h), (publicBatchWrapper86_f842 a h), kzero]


theorem blockAt_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 3).isDummy * ((row a 3).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 63) = bnot (row a 3).isDummy := by rw [(publicBatchWrapper86_f117 a h), dummyWireEq_3 a h]
  intro j; fin_cases j
  · show bnot (row a 3).isDummy * (a (.virt 605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f843 a h), ← (publicBatchWrapper86_f844 a h), (publicBatchWrapper86_f845 a h), kzero]
  · show bnot (row a 3).isDummy * (a (.virt 606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f846 a h), ← (publicBatchWrapper86_f847 a h), (publicBatchWrapper86_f848 a h), kzero]
  · show bnot (row a 3).isDummy * (a (.virt 607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f849 a h), ← (publicBatchWrapper86_f850 a h), (publicBatchWrapper86_f851 a h), kzero]
  · show bnot (row a 3).isDummy * (a (.virt 608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f852 a h), ← (publicBatchWrapper86_f853 a h), (publicBatchWrapper86_f854 a h), kzero]


theorem numberAt_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 3).isDummy * ((row a 3).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 3 63) = bnot (row a 3).isDummy := by rw [(publicBatchWrapper86_f117 a h), dummyWireEq_3 a h]
  show bnot (row a 3).isDummy * (a (.virt 609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f855 a h), ← (publicBatchWrapper86_f856 a h), (publicBatchWrapper86_f857 a h), kzero]


theorem countAt_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 3).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 602)).val = 32
  rw [(publicBatchWrapper86_f3 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_4 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 5 43) = (row a 4).isDummy := by
  rw [(publicBatchWrapper86_f124 a h), (publicBatchWrapper86_f122 a h), (publicBatchWrapper86_f123 a h)]; rfl


theorem dummyAt_4 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 4) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f118 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f119 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f120 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f121 a h); rw [kzero] at e; exact e


theorem assetAt_4 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 4).isDummy * ((row a 4).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 19) = bnot (row a 4).isDummy := by rw [(publicBatchWrapper86_f125 a h), dummyWireEq_4 a h]
  show bnot (row a 4).isDummy * (a (.virt 803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f858 a h), ← (publicBatchWrapper86_f859 a h), (publicBatchWrapper86_f860 a h), kzero]


theorem feeAt_4 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 4).isDummy * ((row a 4).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 19) = bnot (row a 4).isDummy := by rw [(publicBatchWrapper86_f125 a h), dummyWireEq_4 a h]
  show bnot (row a 4).isDummy * (a (.virt 804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f861 a h), ← (publicBatchWrapper86_f862 a h), (publicBatchWrapper86_f863 a h), kzero]


theorem blockAt_4 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 4).isDummy * ((row a 4).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 19) = bnot (row a 4).isDummy := by rw [(publicBatchWrapper86_f125 a h), dummyWireEq_4 a h]
  intro j; fin_cases j
  · show bnot (row a 4).isDummy * (a (.virt 805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f864 a h), ← (publicBatchWrapper86_f865 a h), (publicBatchWrapper86_f866 a h), kzero]
  · show bnot (row a 4).isDummy * (a (.virt 806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f867 a h), ← (publicBatchWrapper86_f868 a h), (publicBatchWrapper86_f869 a h), kzero]
  · show bnot (row a 4).isDummy * (a (.virt 807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f870 a h), ← (publicBatchWrapper86_f871 a h), (publicBatchWrapper86_f872 a h), kzero]
  · show bnot (row a 4).isDummy * (a (.virt 808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f873 a h), ← (publicBatchWrapper86_f874 a h), (publicBatchWrapper86_f875 a h), kzero]


theorem numberAt_4 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 4).isDummy * ((row a 4).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 19) = bnot (row a 4).isDummy := by rw [(publicBatchWrapper86_f125 a h), dummyWireEq_4 a h]
  show bnot (row a 4).isDummy * (a (.virt 809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f876 a h), ← (publicBatchWrapper86_f877 a h), (publicBatchWrapper86_f878 a h), kzero]


theorem countAt_4 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 4).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 802)).val = 32
  rw [(publicBatchWrapper86_f4 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_5 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 7 7) = (row a 5).isDummy := by
  rw [(publicBatchWrapper86_f132 a h), (publicBatchWrapper86_f130 a h), (publicBatchWrapper86_f131 a h)]; rfl


theorem dummyAt_5 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 5) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f126 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f127 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f128 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f129 a h); rw [kzero] at e; exact e


theorem assetAt_5 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 5).isDummy * ((row a 5).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 55) = bnot (row a 5).isDummy := by rw [(publicBatchWrapper86_f133 a h), dummyWireEq_5 a h]
  show bnot (row a 5).isDummy * (a (.virt 1003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f879 a h), ← (publicBatchWrapper86_f880 a h), (publicBatchWrapper86_f881 a h), kzero]


theorem feeAt_5 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 5).isDummy * ((row a 5).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 55) = bnot (row a 5).isDummy := by rw [(publicBatchWrapper86_f133 a h), dummyWireEq_5 a h]
  show bnot (row a 5).isDummy * (a (.virt 1004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f882 a h), ← (publicBatchWrapper86_f883 a h), (publicBatchWrapper86_f884 a h), kzero]


theorem blockAt_5 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 5).isDummy * ((row a 5).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 55) = bnot (row a 5).isDummy := by rw [(publicBatchWrapper86_f133 a h), dummyWireEq_5 a h]
  intro j; fin_cases j
  · show bnot (row a 5).isDummy * (a (.virt 1005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f885 a h), ← (publicBatchWrapper86_f886 a h), (publicBatchWrapper86_f887 a h), kzero]
  · show bnot (row a 5).isDummy * (a (.virt 1006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f888 a h), ← (publicBatchWrapper86_f889 a h), (publicBatchWrapper86_f890 a h), kzero]
  · show bnot (row a 5).isDummy * (a (.virt 1007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f891 a h), ← (publicBatchWrapper86_f892 a h), (publicBatchWrapper86_f893 a h), kzero]
  · show bnot (row a 5).isDummy * (a (.virt 1008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f894 a h), ← (publicBatchWrapper86_f895 a h), (publicBatchWrapper86_f896 a h), kzero]


theorem numberAt_5 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 5).isDummy * ((row a 5).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 6 55) = bnot (row a 5).isDummy := by rw [(publicBatchWrapper86_f133 a h), dummyWireEq_5 a h]
  show bnot (row a 5).isDummy * (a (.virt 1009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f897 a h), ← (publicBatchWrapper86_f898 a h), (publicBatchWrapper86_f899 a h), kzero]


theorem countAt_5 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 5).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 1002)).val = 32
  rw [(publicBatchWrapper86_f5 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_6 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 7 51) = (row a 6).isDummy := by
  rw [(publicBatchWrapper86_f140 a h), (publicBatchWrapper86_f138 a h), (publicBatchWrapper86_f139 a h)]; rfl


theorem dummyAt_6 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 6) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f134 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f135 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f136 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f137 a h); rw [kzero] at e; exact e


theorem assetAt_6 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 6).isDummy * ((row a 6).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 11) = bnot (row a 6).isDummy := by rw [(publicBatchWrapper86_f141 a h), dummyWireEq_6 a h]
  show bnot (row a 6).isDummy * (a (.virt 1203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f900 a h), ← (publicBatchWrapper86_f901 a h), (publicBatchWrapper86_f902 a h), kzero]


theorem feeAt_6 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 6).isDummy * ((row a 6).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 11) = bnot (row a 6).isDummy := by rw [(publicBatchWrapper86_f141 a h), dummyWireEq_6 a h]
  show bnot (row a 6).isDummy * (a (.virt 1204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f903 a h), ← (publicBatchWrapper86_f904 a h), (publicBatchWrapper86_f905 a h), kzero]


theorem blockAt_6 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 6).isDummy * ((row a 6).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 11) = bnot (row a 6).isDummy := by rw [(publicBatchWrapper86_f141 a h), dummyWireEq_6 a h]
  intro j; fin_cases j
  · show bnot (row a 6).isDummy * (a (.virt 1205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f906 a h), ← (publicBatchWrapper86_f907 a h), (publicBatchWrapper86_f908 a h), kzero]
  · show bnot (row a 6).isDummy * (a (.virt 1206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f909 a h), ← (publicBatchWrapper86_f910 a h), (publicBatchWrapper86_f911 a h), kzero]
  · show bnot (row a 6).isDummy * (a (.virt 1207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f912 a h), ← (publicBatchWrapper86_f913 a h), (publicBatchWrapper86_f914 a h), kzero]
  · show bnot (row a 6).isDummy * (a (.virt 1208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f915 a h), ← (publicBatchWrapper86_f916 a h), (publicBatchWrapper86_f917 a h), kzero]


theorem numberAt_6 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 6).isDummy * ((row a 6).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 11) = bnot (row a 6).isDummy := by rw [(publicBatchWrapper86_f141 a h), dummyWireEq_6 a h]
  show bnot (row a 6).isDummy * (a (.virt 1209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f918 a h), ← (publicBatchWrapper86_f919 a h), (publicBatchWrapper86_f920 a h), kzero]


theorem countAt_6 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 6).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 1202)).val = 32
  rw [(publicBatchWrapper86_f6 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_7 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 9 15) = (row a 7).isDummy := by
  rw [(publicBatchWrapper86_f148 a h), (publicBatchWrapper86_f146 a h), (publicBatchWrapper86_f147 a h)]; rfl


theorem dummyAt_7 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 7) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f142 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f143 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f144 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f145 a h); rw [kzero] at e; exact e


theorem assetAt_7 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 7).isDummy * ((row a 7).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 47) = bnot (row a 7).isDummy := by rw [(publicBatchWrapper86_f149 a h), dummyWireEq_7 a h]
  show bnot (row a 7).isDummy * (a (.virt 1403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f921 a h), ← (publicBatchWrapper86_f922 a h), (publicBatchWrapper86_f923 a h), kzero]


theorem feeAt_7 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 7).isDummy * ((row a 7).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 47) = bnot (row a 7).isDummy := by rw [(publicBatchWrapper86_f149 a h), dummyWireEq_7 a h]
  show bnot (row a 7).isDummy * (a (.virt 1404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f924 a h), ← (publicBatchWrapper86_f925 a h), (publicBatchWrapper86_f926 a h), kzero]


theorem blockAt_7 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 7).isDummy * ((row a 7).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 47) = bnot (row a 7).isDummy := by rw [(publicBatchWrapper86_f149 a h), dummyWireEq_7 a h]
  intro j; fin_cases j
  · show bnot (row a 7).isDummy * (a (.virt 1405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f927 a h), ← (publicBatchWrapper86_f928 a h), (publicBatchWrapper86_f929 a h), kzero]
  · show bnot (row a 7).isDummy * (a (.virt 1406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f930 a h), ← (publicBatchWrapper86_f931 a h), (publicBatchWrapper86_f932 a h), kzero]
  · show bnot (row a 7).isDummy * (a (.virt 1407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f933 a h), ← (publicBatchWrapper86_f934 a h), (publicBatchWrapper86_f935 a h), kzero]
  · show bnot (row a 7).isDummy * (a (.virt 1408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f936 a h), ← (publicBatchWrapper86_f937 a h), (publicBatchWrapper86_f938 a h), kzero]


theorem numberAt_7 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 7).isDummy * ((row a 7).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 8 47) = bnot (row a 7).isDummy := by rw [(publicBatchWrapper86_f149 a h), dummyWireEq_7 a h]
  show bnot (row a 7).isDummy * (a (.virt 1409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f939 a h), ← (publicBatchWrapper86_f940 a h), (publicBatchWrapper86_f941 a h), kzero]


theorem countAt_7 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 7).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 1402)).val = 32
  rw [(publicBatchWrapper86_f7 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_8 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 9 59) = (row a 8).isDummy := by
  rw [(publicBatchWrapper86_f156 a h), (publicBatchWrapper86_f154 a h), (publicBatchWrapper86_f155 a h)]; rfl


theorem dummyAt_8 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 8) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f150 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f151 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f152 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f153 a h); rw [kzero] at e; exact e


theorem assetAt_8 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 8).isDummy * ((row a 8).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 3) = bnot (row a 8).isDummy := by rw [(publicBatchWrapper86_f157 a h), dummyWireEq_8 a h]
  show bnot (row a 8).isDummy * (a (.virt 1603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f942 a h), ← (publicBatchWrapper86_f943 a h), (publicBatchWrapper86_f944 a h), kzero]


theorem feeAt_8 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 8).isDummy * ((row a 8).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 3) = bnot (row a 8).isDummy := by rw [(publicBatchWrapper86_f157 a h), dummyWireEq_8 a h]
  show bnot (row a 8).isDummy * (a (.virt 1604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f945 a h), ← (publicBatchWrapper86_f946 a h), (publicBatchWrapper86_f947 a h), kzero]


theorem blockAt_8 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 8).isDummy * ((row a 8).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 3) = bnot (row a 8).isDummy := by rw [(publicBatchWrapper86_f157 a h), dummyWireEq_8 a h]
  intro j; fin_cases j
  · show bnot (row a 8).isDummy * (a (.virt 1605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f948 a h), ← (publicBatchWrapper86_f949 a h), (publicBatchWrapper86_f950 a h), kzero]
  · show bnot (row a 8).isDummy * (a (.virt 1606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f951 a h), ← (publicBatchWrapper86_f952 a h), (publicBatchWrapper86_f953 a h), kzero]
  · show bnot (row a 8).isDummy * (a (.virt 1607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f954 a h), ← (publicBatchWrapper86_f955 a h), (publicBatchWrapper86_f956 a h), kzero]
  · show bnot (row a 8).isDummy * (a (.virt 1608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f957 a h), ← (publicBatchWrapper86_f958 a h), (publicBatchWrapper86_f959 a h), kzero]


theorem numberAt_8 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 8).isDummy * ((row a 8).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 3) = bnot (row a 8).isDummy := by rw [(publicBatchWrapper86_f157 a h), dummyWireEq_8 a h]
  show bnot (row a 8).isDummy * (a (.virt 1609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f960 a h), ← (publicBatchWrapper86_f961 a h), (publicBatchWrapper86_f962 a h), kzero]


theorem countAt_8 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 8).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 1602)).val = 32
  rw [(publicBatchWrapper86_f8 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_9 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 11 23) = (row a 9).isDummy := by
  rw [(publicBatchWrapper86_f164 a h), (publicBatchWrapper86_f162 a h), (publicBatchWrapper86_f163 a h)]; rfl


theorem dummyAt_9 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 9) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f158 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f159 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f160 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f161 a h); rw [kzero] at e; exact e


theorem assetAt_9 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 9).isDummy * ((row a 9).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 39) = bnot (row a 9).isDummy := by rw [(publicBatchWrapper86_f165 a h), dummyWireEq_9 a h]
  show bnot (row a 9).isDummy * (a (.virt 1803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f963 a h), ← (publicBatchWrapper86_f964 a h), (publicBatchWrapper86_f965 a h), kzero]


theorem feeAt_9 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 9).isDummy * ((row a 9).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 39) = bnot (row a 9).isDummy := by rw [(publicBatchWrapper86_f165 a h), dummyWireEq_9 a h]
  show bnot (row a 9).isDummy * (a (.virt 1804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f966 a h), ← (publicBatchWrapper86_f967 a h), (publicBatchWrapper86_f968 a h), kzero]


theorem blockAt_9 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 9).isDummy * ((row a 9).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 39) = bnot (row a 9).isDummy := by rw [(publicBatchWrapper86_f165 a h), dummyWireEq_9 a h]
  intro j; fin_cases j
  · show bnot (row a 9).isDummy * (a (.virt 1805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f969 a h), ← (publicBatchWrapper86_f970 a h), (publicBatchWrapper86_f971 a h), kzero]
  · show bnot (row a 9).isDummy * (a (.virt 1806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f972 a h), ← (publicBatchWrapper86_f973 a h), (publicBatchWrapper86_f974 a h), kzero]
  · show bnot (row a 9).isDummy * (a (.virt 1807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f975 a h), ← (publicBatchWrapper86_f976 a h), (publicBatchWrapper86_f977 a h), kzero]
  · show bnot (row a 9).isDummy * (a (.virt 1808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f978 a h), ← (publicBatchWrapper86_f979 a h), (publicBatchWrapper86_f980 a h), kzero]


theorem numberAt_9 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 9).isDummy * ((row a 9).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 39) = bnot (row a 9).isDummy := by rw [(publicBatchWrapper86_f165 a h), dummyWireEq_9 a h]
  show bnot (row a 9).isDummy * (a (.virt 1809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f981 a h), ← (publicBatchWrapper86_f982 a h), (publicBatchWrapper86_f983 a h), kzero]


theorem countAt_9 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 9).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 1802)).val = 32
  rw [(publicBatchWrapper86_f9 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_10 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 11 67) = (row a 10).isDummy := by
  rw [(publicBatchWrapper86_f172 a h), (publicBatchWrapper86_f170 a h), (publicBatchWrapper86_f171 a h)]; rfl


theorem dummyAt_10 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 10) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f166 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f167 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f168 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f169 a h); rw [kzero] at e; exact e


theorem assetAt_10 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 10).isDummy * ((row a 10).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 75) = bnot (row a 10).isDummy := by rw [(publicBatchWrapper86_f173 a h), dummyWireEq_10 a h]
  show bnot (row a 10).isDummy * (a (.virt 2003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f984 a h), ← (publicBatchWrapper86_f985 a h), (publicBatchWrapper86_f986 a h), kzero]


theorem feeAt_10 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 10).isDummy * ((row a 10).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 75) = bnot (row a 10).isDummy := by rw [(publicBatchWrapper86_f173 a h), dummyWireEq_10 a h]
  show bnot (row a 10).isDummy * (a (.virt 2004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f987 a h), ← (publicBatchWrapper86_f988 a h), (publicBatchWrapper86_f989 a h), kzero]


theorem blockAt_10 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 10).isDummy * ((row a 10).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 75) = bnot (row a 10).isDummy := by rw [(publicBatchWrapper86_f173 a h), dummyWireEq_10 a h]
  intro j; fin_cases j
  · show bnot (row a 10).isDummy * (a (.virt 2005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f990 a h), ← (publicBatchWrapper86_f991 a h), (publicBatchWrapper86_f992 a h), kzero]
  · show bnot (row a 10).isDummy * (a (.virt 2006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f993 a h), ← (publicBatchWrapper86_f994 a h), (publicBatchWrapper86_f995 a h), kzero]
  · show bnot (row a 10).isDummy * (a (.virt 2007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f996 a h), ← (publicBatchWrapper86_f997 a h), (publicBatchWrapper86_f998 a h), kzero]
  · show bnot (row a 10).isDummy * (a (.virt 2008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f999 a h), ← (publicBatchWrapper86_f1000 a h), (publicBatchWrapper86_f1001 a h), kzero]


theorem numberAt_10 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 10).isDummy * ((row a 10).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 10 75) = bnot (row a 10).isDummy := by rw [(publicBatchWrapper86_f173 a h), dummyWireEq_10 a h]
  show bnot (row a 10).isDummy * (a (.virt 2009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1002 a h), ← (publicBatchWrapper86_f1003 a h), (publicBatchWrapper86_f1004 a h), kzero]


theorem countAt_10 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 10).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 2002)).val = 32
  rw [(publicBatchWrapper86_f10 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_11 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 13 31) = (row a 11).isDummy := by
  rw [(publicBatchWrapper86_f180 a h), (publicBatchWrapper86_f178 a h), (publicBatchWrapper86_f179 a h)]; rfl


theorem dummyAt_11 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 11) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f174 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f175 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f176 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f177 a h); rw [kzero] at e; exact e


theorem assetAt_11 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 11).isDummy * ((row a 11).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 31) = bnot (row a 11).isDummy := by rw [(publicBatchWrapper86_f181 a h), dummyWireEq_11 a h]
  show bnot (row a 11).isDummy * (a (.virt 2203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1005 a h), ← (publicBatchWrapper86_f1006 a h), (publicBatchWrapper86_f1007 a h), kzero]


theorem feeAt_11 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 11).isDummy * ((row a 11).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 31) = bnot (row a 11).isDummy := by rw [(publicBatchWrapper86_f181 a h), dummyWireEq_11 a h]
  show bnot (row a 11).isDummy * (a (.virt 2204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1008 a h), ← (publicBatchWrapper86_f1009 a h), (publicBatchWrapper86_f1010 a h), kzero]


theorem blockAt_11 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 11).isDummy * ((row a 11).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 31) = bnot (row a 11).isDummy := by rw [(publicBatchWrapper86_f181 a h), dummyWireEq_11 a h]
  intro j; fin_cases j
  · show bnot (row a 11).isDummy * (a (.virt 2205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1011 a h), ← (publicBatchWrapper86_f1012 a h), (publicBatchWrapper86_f1013 a h), kzero]
  · show bnot (row a 11).isDummy * (a (.virt 2206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1014 a h), ← (publicBatchWrapper86_f1015 a h), (publicBatchWrapper86_f1016 a h), kzero]
  · show bnot (row a 11).isDummy * (a (.virt 2207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1017 a h), ← (publicBatchWrapper86_f1018 a h), (publicBatchWrapper86_f1019 a h), kzero]
  · show bnot (row a 11).isDummy * (a (.virt 2208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1020 a h), ← (publicBatchWrapper86_f1021 a h), (publicBatchWrapper86_f1022 a h), kzero]


theorem numberAt_11 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 11).isDummy * ((row a 11).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 31) = bnot (row a 11).isDummy := by rw [(publicBatchWrapper86_f181 a h), dummyWireEq_11 a h]
  show bnot (row a 11).isDummy * (a (.virt 2209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1023 a h), ← (publicBatchWrapper86_f1024 a h), (publicBatchWrapper86_f1025 a h), kzero]


theorem countAt_11 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 11).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 2202)).val = 32
  rw [(publicBatchWrapper86_f11 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_12 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 13 75) = (row a 12).isDummy := by
  rw [(publicBatchWrapper86_f188 a h), (publicBatchWrapper86_f186 a h), (publicBatchWrapper86_f187 a h)]; rfl


theorem dummyAt_12 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 12) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f182 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f183 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f184 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f185 a h); rw [kzero] at e; exact e


theorem assetAt_12 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 12).isDummy * ((row a 12).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 67) = bnot (row a 12).isDummy := by rw [(publicBatchWrapper86_f189 a h), dummyWireEq_12 a h]
  show bnot (row a 12).isDummy * (a (.virt 2403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1026 a h), ← (publicBatchWrapper86_f1027 a h), (publicBatchWrapper86_f1028 a h), kzero]


theorem feeAt_12 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 12).isDummy * ((row a 12).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 67) = bnot (row a 12).isDummy := by rw [(publicBatchWrapper86_f189 a h), dummyWireEq_12 a h]
  show bnot (row a 12).isDummy * (a (.virt 2404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1029 a h), ← (publicBatchWrapper86_f1030 a h), (publicBatchWrapper86_f1031 a h), kzero]


theorem blockAt_12 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 12).isDummy * ((row a 12).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 67) = bnot (row a 12).isDummy := by rw [(publicBatchWrapper86_f189 a h), dummyWireEq_12 a h]
  intro j; fin_cases j
  · show bnot (row a 12).isDummy * (a (.virt 2405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1032 a h), ← (publicBatchWrapper86_f1033 a h), (publicBatchWrapper86_f1034 a h), kzero]
  · show bnot (row a 12).isDummy * (a (.virt 2406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1035 a h), ← (publicBatchWrapper86_f1036 a h), (publicBatchWrapper86_f1037 a h), kzero]
  · show bnot (row a 12).isDummy * (a (.virt 2407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1038 a h), ← (publicBatchWrapper86_f1039 a h), (publicBatchWrapper86_f1040 a h), kzero]
  · show bnot (row a 12).isDummy * (a (.virt 2408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1041 a h), ← (publicBatchWrapper86_f1042 a h), (publicBatchWrapper86_f1043 a h), kzero]


theorem numberAt_12 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 12).isDummy * ((row a 12).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 12 67) = bnot (row a 12).isDummy := by rw [(publicBatchWrapper86_f189 a h), dummyWireEq_12 a h]
  show bnot (row a 12).isDummy * (a (.virt 2409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1044 a h), ← (publicBatchWrapper86_f1045 a h), (publicBatchWrapper86_f1046 a h), kzero]


theorem countAt_12 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 12).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 2402)).val = 32
  rw [(publicBatchWrapper86_f12 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_13 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 14 39) = (row a 13).isDummy := by
  rw [(publicBatchWrapper86_f196 a h), (publicBatchWrapper86_f194 a h), (publicBatchWrapper86_f195 a h)]; rfl


theorem dummyAt_13 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 13) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f190 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f191 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f192 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f193 a h); rw [kzero] at e; exact e


theorem assetAt_13 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 13).isDummy * ((row a 13).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 23) = bnot (row a 13).isDummy := by rw [(publicBatchWrapper86_f197 a h), dummyWireEq_13 a h]
  show bnot (row a 13).isDummy * (a (.virt 2603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1047 a h), ← (publicBatchWrapper86_f1048 a h), (publicBatchWrapper86_f1049 a h), kzero]


theorem feeAt_13 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 13).isDummy * ((row a 13).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 23) = bnot (row a 13).isDummy := by rw [(publicBatchWrapper86_f197 a h), dummyWireEq_13 a h]
  show bnot (row a 13).isDummy * (a (.virt 2604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1050 a h), ← (publicBatchWrapper86_f1051 a h), (publicBatchWrapper86_f1052 a h), kzero]


theorem blockAt_13 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 13).isDummy * ((row a 13).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 23) = bnot (row a 13).isDummy := by rw [(publicBatchWrapper86_f197 a h), dummyWireEq_13 a h]
  intro j; fin_cases j
  · show bnot (row a 13).isDummy * (a (.virt 2605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1053 a h), ← (publicBatchWrapper86_f1054 a h), (publicBatchWrapper86_f1055 a h), kzero]
  · show bnot (row a 13).isDummy * (a (.virt 2606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1056 a h), ← (publicBatchWrapper86_f1057 a h), (publicBatchWrapper86_f1058 a h), kzero]
  · show bnot (row a 13).isDummy * (a (.virt 2607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1059 a h), ← (publicBatchWrapper86_f1060 a h), (publicBatchWrapper86_f1061 a h), kzero]
  · show bnot (row a 13).isDummy * (a (.virt 2608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1062 a h), ← (publicBatchWrapper86_f1063 a h), (publicBatchWrapper86_f1064 a h), kzero]


theorem numberAt_13 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 13).isDummy * ((row a 13).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 23) = bnot (row a 13).isDummy := by rw [(publicBatchWrapper86_f197 a h), dummyWireEq_13 a h]
  show bnot (row a 13).isDummy * (a (.virt 2609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1065 a h), ← (publicBatchWrapper86_f1066 a h), (publicBatchWrapper86_f1067 a h), kzero]


theorem countAt_13 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 13).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 2602)).val = 32
  rw [(publicBatchWrapper86_f13 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_14 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 16 3) = (row a 14).isDummy := by
  rw [(publicBatchWrapper86_f204 a h), (publicBatchWrapper86_f202 a h), (publicBatchWrapper86_f203 a h)]; rfl


theorem dummyAt_14 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 14) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f198 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f199 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f200 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f201 a h); rw [kzero] at e; exact e


theorem assetAt_14 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 14).isDummy * ((row a 14).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 59) = bnot (row a 14).isDummy := by rw [(publicBatchWrapper86_f205 a h), dummyWireEq_14 a h]
  show bnot (row a 14).isDummy * (a (.virt 2803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1068 a h), ← (publicBatchWrapper86_f1069 a h), (publicBatchWrapper86_f1070 a h), kzero]


theorem feeAt_14 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 14).isDummy * ((row a 14).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 59) = bnot (row a 14).isDummy := by rw [(publicBatchWrapper86_f205 a h), dummyWireEq_14 a h]
  show bnot (row a 14).isDummy * (a (.virt 2804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1071 a h), ← (publicBatchWrapper86_f1072 a h), (publicBatchWrapper86_f1073 a h), kzero]


theorem blockAt_14 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 14).isDummy * ((row a 14).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 59) = bnot (row a 14).isDummy := by rw [(publicBatchWrapper86_f205 a h), dummyWireEq_14 a h]
  intro j; fin_cases j
  · show bnot (row a 14).isDummy * (a (.virt 2805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1074 a h), ← (publicBatchWrapper86_f1075 a h), (publicBatchWrapper86_f1076 a h), kzero]
  · show bnot (row a 14).isDummy * (a (.virt 2806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1077 a h), ← (publicBatchWrapper86_f1078 a h), (publicBatchWrapper86_f1079 a h), kzero]
  · show bnot (row a 14).isDummy * (a (.virt 2807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1080 a h), ← (publicBatchWrapper86_f1081 a h), (publicBatchWrapper86_f1082 a h), kzero]
  · show bnot (row a 14).isDummy * (a (.virt 2808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1083 a h), ← (publicBatchWrapper86_f1084 a h), (publicBatchWrapper86_f1085 a h), kzero]


theorem numberAt_14 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 14).isDummy * ((row a 14).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 15 59) = bnot (row a 14).isDummy := by rw [(publicBatchWrapper86_f205 a h), dummyWireEq_14 a h]
  show bnot (row a 14).isDummy * (a (.virt 2809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1086 a h), ← (publicBatchWrapper86_f1087 a h), (publicBatchWrapper86_f1088 a h), kzero]


theorem countAt_14 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 14).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 2802)).val = 32
  rw [(publicBatchWrapper86_f14 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_15 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 16 47) = (row a 15).isDummy := by
  rw [(publicBatchWrapper86_f212 a h), (publicBatchWrapper86_f210 a h), (publicBatchWrapper86_f211 a h)]; rfl


theorem dummyAt_15 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 15) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f206 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f207 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f208 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f209 a h); rw [kzero] at e; exact e


theorem assetAt_15 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 15).isDummy * ((row a 15).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 15) = bnot (row a 15).isDummy := by rw [(publicBatchWrapper86_f213 a h), dummyWireEq_15 a h]
  show bnot (row a 15).isDummy * (a (.virt 3003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1089 a h), ← (publicBatchWrapper86_f1090 a h), (publicBatchWrapper86_f1091 a h), kzero]


theorem feeAt_15 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 15).isDummy * ((row a 15).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 15) = bnot (row a 15).isDummy := by rw [(publicBatchWrapper86_f213 a h), dummyWireEq_15 a h]
  show bnot (row a 15).isDummy * (a (.virt 3004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1092 a h), ← (publicBatchWrapper86_f1093 a h), (publicBatchWrapper86_f1094 a h), kzero]


theorem blockAt_15 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 15).isDummy * ((row a 15).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 15) = bnot (row a 15).isDummy := by rw [(publicBatchWrapper86_f213 a h), dummyWireEq_15 a h]
  intro j; fin_cases j
  · show bnot (row a 15).isDummy * (a (.virt 3005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1095 a h), ← (publicBatchWrapper86_f1096 a h), (publicBatchWrapper86_f1097 a h), kzero]
  · show bnot (row a 15).isDummy * (a (.virt 3006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1098 a h), ← (publicBatchWrapper86_f1099 a h), (publicBatchWrapper86_f1100 a h), kzero]
  · show bnot (row a 15).isDummy * (a (.virt 3007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1101 a h), ← (publicBatchWrapper86_f1102 a h), (publicBatchWrapper86_f1103 a h), kzero]
  · show bnot (row a 15).isDummy * (a (.virt 3008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1104 a h), ← (publicBatchWrapper86_f1105 a h), (publicBatchWrapper86_f1106 a h), kzero]


theorem numberAt_15 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 15).isDummy * ((row a 15).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 15) = bnot (row a 15).isDummy := by rw [(publicBatchWrapper86_f213 a h), dummyWireEq_15 a h]
  show bnot (row a 15).isDummy * (a (.virt 3009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1107 a h), ← (publicBatchWrapper86_f1108 a h), (publicBatchWrapper86_f1109 a h), kzero]


theorem countAt_15 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 15).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 3002)).val = 32
  rw [(publicBatchWrapper86_f15 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_16 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 18 11) = (row a 16).isDummy := by
  rw [(publicBatchWrapper86_f220 a h), (publicBatchWrapper86_f218 a h), (publicBatchWrapper86_f219 a h)]; rfl


theorem dummyAt_16 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 16) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f214 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f215 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f216 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f217 a h); rw [kzero] at e; exact e


theorem assetAt_16 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 16).isDummy * ((row a 16).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 51) = bnot (row a 16).isDummy := by rw [(publicBatchWrapper86_f221 a h), dummyWireEq_16 a h]
  show bnot (row a 16).isDummy * (a (.virt 3203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1110 a h), ← (publicBatchWrapper86_f1111 a h), (publicBatchWrapper86_f1112 a h), kzero]


theorem feeAt_16 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 16).isDummy * ((row a 16).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 51) = bnot (row a 16).isDummy := by rw [(publicBatchWrapper86_f221 a h), dummyWireEq_16 a h]
  show bnot (row a 16).isDummy * (a (.virt 3204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1113 a h), ← (publicBatchWrapper86_f1114 a h), (publicBatchWrapper86_f1115 a h), kzero]


theorem blockAt_16 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 16).isDummy * ((row a 16).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 51) = bnot (row a 16).isDummy := by rw [(publicBatchWrapper86_f221 a h), dummyWireEq_16 a h]
  intro j; fin_cases j
  · show bnot (row a 16).isDummy * (a (.virt 3205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1116 a h), ← (publicBatchWrapper86_f1117 a h), (publicBatchWrapper86_f1118 a h), kzero]
  · show bnot (row a 16).isDummy * (a (.virt 3206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1119 a h), ← (publicBatchWrapper86_f1120 a h), (publicBatchWrapper86_f1121 a h), kzero]
  · show bnot (row a 16).isDummy * (a (.virt 3207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1122 a h), ← (publicBatchWrapper86_f1123 a h), (publicBatchWrapper86_f1124 a h), kzero]
  · show bnot (row a 16).isDummy * (a (.virt 3208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1125 a h), ← (publicBatchWrapper86_f1126 a h), (publicBatchWrapper86_f1127 a h), kzero]


theorem numberAt_16 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 16).isDummy * ((row a 16).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 17 51) = bnot (row a 16).isDummy := by rw [(publicBatchWrapper86_f221 a h), dummyWireEq_16 a h]
  show bnot (row a 16).isDummy * (a (.virt 3209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1128 a h), ← (publicBatchWrapper86_f1129 a h), (publicBatchWrapper86_f1130 a h), kzero]


theorem countAt_16 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 16).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 3202)).val = 32
  rw [(publicBatchWrapper86_f16 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_17 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 18 55) = (row a 17).isDummy := by
  rw [(publicBatchWrapper86_f228 a h), (publicBatchWrapper86_f226 a h), (publicBatchWrapper86_f227 a h)]; rfl


theorem dummyAt_17 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 17) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f222 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f223 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f224 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f225 a h); rw [kzero] at e; exact e


theorem assetAt_17 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 17).isDummy * ((row a 17).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 7) = bnot (row a 17).isDummy := by rw [(publicBatchWrapper86_f229 a h), dummyWireEq_17 a h]
  show bnot (row a 17).isDummy * (a (.virt 3403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1131 a h), ← (publicBatchWrapper86_f1132 a h), (publicBatchWrapper86_f1133 a h), kzero]


theorem feeAt_17 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 17).isDummy * ((row a 17).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 7) = bnot (row a 17).isDummy := by rw [(publicBatchWrapper86_f229 a h), dummyWireEq_17 a h]
  show bnot (row a 17).isDummy * (a (.virt 3404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1134 a h), ← (publicBatchWrapper86_f1135 a h), (publicBatchWrapper86_f1136 a h), kzero]


theorem blockAt_17 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 17).isDummy * ((row a 17).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 7) = bnot (row a 17).isDummy := by rw [(publicBatchWrapper86_f229 a h), dummyWireEq_17 a h]
  intro j; fin_cases j
  · show bnot (row a 17).isDummy * (a (.virt 3405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1137 a h), ← (publicBatchWrapper86_f1138 a h), (publicBatchWrapper86_f1139 a h), kzero]
  · show bnot (row a 17).isDummy * (a (.virt 3406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1140 a h), ← (publicBatchWrapper86_f1141 a h), (publicBatchWrapper86_f1142 a h), kzero]
  · show bnot (row a 17).isDummy * (a (.virt 3407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1143 a h), ← (publicBatchWrapper86_f1144 a h), (publicBatchWrapper86_f1145 a h), kzero]
  · show bnot (row a 17).isDummy * (a (.virt 3408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1146 a h), ← (publicBatchWrapper86_f1147 a h), (publicBatchWrapper86_f1148 a h), kzero]


theorem numberAt_17 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 17).isDummy * ((row a 17).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 7) = bnot (row a 17).isDummy := by rw [(publicBatchWrapper86_f229 a h), dummyWireEq_17 a h]
  show bnot (row a 17).isDummy * (a (.virt 3409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1149 a h), ← (publicBatchWrapper86_f1150 a h), (publicBatchWrapper86_f1151 a h), kzero]


theorem countAt_17 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 17).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 3402)).val = 32
  rw [(publicBatchWrapper86_f17 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_18 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 20 19) = (row a 18).isDummy := by
  rw [(publicBatchWrapper86_f236 a h), (publicBatchWrapper86_f234 a h), (publicBatchWrapper86_f235 a h)]; rfl


theorem dummyAt_18 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 18) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f230 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f231 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f232 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f233 a h); rw [kzero] at e; exact e


theorem assetAt_18 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 18).isDummy * ((row a 18).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 43) = bnot (row a 18).isDummy := by rw [(publicBatchWrapper86_f237 a h), dummyWireEq_18 a h]
  show bnot (row a 18).isDummy * (a (.virt 3603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1152 a h), ← (publicBatchWrapper86_f1153 a h), (publicBatchWrapper86_f1154 a h), kzero]


theorem feeAt_18 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 18).isDummy * ((row a 18).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 43) = bnot (row a 18).isDummy := by rw [(publicBatchWrapper86_f237 a h), dummyWireEq_18 a h]
  show bnot (row a 18).isDummy * (a (.virt 3604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1155 a h), ← (publicBatchWrapper86_f1156 a h), (publicBatchWrapper86_f1157 a h), kzero]


theorem blockAt_18 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 18).isDummy * ((row a 18).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 43) = bnot (row a 18).isDummy := by rw [(publicBatchWrapper86_f237 a h), dummyWireEq_18 a h]
  intro j; fin_cases j
  · show bnot (row a 18).isDummy * (a (.virt 3605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1158 a h), ← (publicBatchWrapper86_f1159 a h), (publicBatchWrapper86_f1160 a h), kzero]
  · show bnot (row a 18).isDummy * (a (.virt 3606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1161 a h), ← (publicBatchWrapper86_f1162 a h), (publicBatchWrapper86_f1163 a h), kzero]
  · show bnot (row a 18).isDummy * (a (.virt 3607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1164 a h), ← (publicBatchWrapper86_f1165 a h), (publicBatchWrapper86_f1166 a h), kzero]
  · show bnot (row a 18).isDummy * (a (.virt 3608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1167 a h), ← (publicBatchWrapper86_f1168 a h), (publicBatchWrapper86_f1169 a h), kzero]


theorem numberAt_18 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 18).isDummy * ((row a 18).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 43) = bnot (row a 18).isDummy := by rw [(publicBatchWrapper86_f237 a h), dummyWireEq_18 a h]
  show bnot (row a 18).isDummy * (a (.virt 3609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1170 a h), ← (publicBatchWrapper86_f1171 a h), (publicBatchWrapper86_f1172 a h), kzero]


theorem countAt_18 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 18).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 3602)).val = 32
  rw [(publicBatchWrapper86_f18 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_19 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 20 63) = (row a 19).isDummy := by
  rw [(publicBatchWrapper86_f244 a h), (publicBatchWrapper86_f242 a h), (publicBatchWrapper86_f243 a h)]; rfl


theorem dummyAt_19 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 19) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f238 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f239 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f240 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f241 a h); rw [kzero] at e; exact e


theorem assetAt_19 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 19).isDummy * ((row a 19).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 79) = bnot (row a 19).isDummy := by rw [(publicBatchWrapper86_f245 a h), dummyWireEq_19 a h]
  show bnot (row a 19).isDummy * (a (.virt 3803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1173 a h), ← (publicBatchWrapper86_f1174 a h), (publicBatchWrapper86_f1175 a h), kzero]


theorem feeAt_19 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 19).isDummy * ((row a 19).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 79) = bnot (row a 19).isDummy := by rw [(publicBatchWrapper86_f245 a h), dummyWireEq_19 a h]
  show bnot (row a 19).isDummy * (a (.virt 3804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1176 a h), ← (publicBatchWrapper86_f1177 a h), (publicBatchWrapper86_f1178 a h), kzero]


theorem blockAt_19 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 19).isDummy * ((row a 19).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 79) = bnot (row a 19).isDummy := by rw [(publicBatchWrapper86_f245 a h), dummyWireEq_19 a h]
  intro j; fin_cases j
  · show bnot (row a 19).isDummy * (a (.virt 3805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1179 a h), ← (publicBatchWrapper86_f1180 a h), (publicBatchWrapper86_f1181 a h), kzero]
  · show bnot (row a 19).isDummy * (a (.virt 3806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1182 a h), ← (publicBatchWrapper86_f1183 a h), (publicBatchWrapper86_f1184 a h), kzero]
  · show bnot (row a 19).isDummy * (a (.virt 3807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1185 a h), ← (publicBatchWrapper86_f1186 a h), (publicBatchWrapper86_f1187 a h), kzero]
  · show bnot (row a 19).isDummy * (a (.virt 3808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1188 a h), ← (publicBatchWrapper86_f1189 a h), (publicBatchWrapper86_f1190 a h), kzero]


theorem numberAt_19 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 19).isDummy * ((row a 19).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 19 79) = bnot (row a 19).isDummy := by rw [(publicBatchWrapper86_f245 a h), dummyWireEq_19 a h]
  show bnot (row a 19).isDummy * (a (.virt 3809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1191 a h), ← (publicBatchWrapper86_f1192 a h), (publicBatchWrapper86_f1193 a h), kzero]


theorem countAt_19 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 19).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 3802)).val = 32
  rw [(publicBatchWrapper86_f19 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_20 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 22 27) = (row a 20).isDummy := by
  rw [(publicBatchWrapper86_f252 a h), (publicBatchWrapper86_f250 a h), (publicBatchWrapper86_f251 a h)]; rfl


theorem dummyAt_20 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 20) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f246 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f247 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f248 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f249 a h); rw [kzero] at e; exact e


theorem assetAt_20 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 20).isDummy * ((row a 20).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 35) = bnot (row a 20).isDummy := by rw [(publicBatchWrapper86_f253 a h), dummyWireEq_20 a h]
  show bnot (row a 20).isDummy * (a (.virt 4003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1194 a h), ← (publicBatchWrapper86_f1195 a h), (publicBatchWrapper86_f1196 a h), kzero]


theorem feeAt_20 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 20).isDummy * ((row a 20).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 35) = bnot (row a 20).isDummy := by rw [(publicBatchWrapper86_f253 a h), dummyWireEq_20 a h]
  show bnot (row a 20).isDummy * (a (.virt 4004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1197 a h), ← (publicBatchWrapper86_f1198 a h), (publicBatchWrapper86_f1199 a h), kzero]


theorem blockAt_20 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 20).isDummy * ((row a 20).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 35) = bnot (row a 20).isDummy := by rw [(publicBatchWrapper86_f253 a h), dummyWireEq_20 a h]
  intro j; fin_cases j
  · show bnot (row a 20).isDummy * (a (.virt 4005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1200 a h), ← (publicBatchWrapper86_f1201 a h), (publicBatchWrapper86_f1202 a h), kzero]
  · show bnot (row a 20).isDummy * (a (.virt 4006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1203 a h), ← (publicBatchWrapper86_f1204 a h), (publicBatchWrapper86_f1205 a h), kzero]
  · show bnot (row a 20).isDummy * (a (.virt 4007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1206 a h), ← (publicBatchWrapper86_f1207 a h), (publicBatchWrapper86_f1208 a h), kzero]
  · show bnot (row a 20).isDummy * (a (.virt 4008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1209 a h), ← (publicBatchWrapper86_f1210 a h), (publicBatchWrapper86_f1211 a h), kzero]


theorem numberAt_20 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 20).isDummy * ((row a 20).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 35) = bnot (row a 20).isDummy := by rw [(publicBatchWrapper86_f253 a h), dummyWireEq_20 a h]
  show bnot (row a 20).isDummy * (a (.virt 4009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1212 a h), ← (publicBatchWrapper86_f1213 a h), (publicBatchWrapper86_f1214 a h), kzero]


theorem countAt_20 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 20).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 4002)).val = 32
  rw [(publicBatchWrapper86_f20 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_21 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 22 71) = (row a 21).isDummy := by
  rw [(publicBatchWrapper86_f260 a h), (publicBatchWrapper86_f258 a h), (publicBatchWrapper86_f259 a h)]; rfl


theorem dummyAt_21 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 21) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f254 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f255 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f256 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f257 a h); rw [kzero] at e; exact e


theorem assetAt_21 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 21).isDummy * ((row a 21).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 71) = bnot (row a 21).isDummy := by rw [(publicBatchWrapper86_f261 a h), dummyWireEq_21 a h]
  show bnot (row a 21).isDummy * (a (.virt 4203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1215 a h), ← (publicBatchWrapper86_f1216 a h), (publicBatchWrapper86_f1217 a h), kzero]


theorem feeAt_21 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 21).isDummy * ((row a 21).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 71) = bnot (row a 21).isDummy := by rw [(publicBatchWrapper86_f261 a h), dummyWireEq_21 a h]
  show bnot (row a 21).isDummy * (a (.virt 4204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1218 a h), ← (publicBatchWrapper86_f1219 a h), (publicBatchWrapper86_f1220 a h), kzero]


theorem blockAt_21 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 21).isDummy * ((row a 21).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 71) = bnot (row a 21).isDummy := by rw [(publicBatchWrapper86_f261 a h), dummyWireEq_21 a h]
  intro j; fin_cases j
  · show bnot (row a 21).isDummy * (a (.virt 4205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1221 a h), ← (publicBatchWrapper86_f1222 a h), (publicBatchWrapper86_f1223 a h), kzero]
  · show bnot (row a 21).isDummy * (a (.virt 4206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1224 a h), ← (publicBatchWrapper86_f1225 a h), (publicBatchWrapper86_f1226 a h), kzero]
  · show bnot (row a 21).isDummy * (a (.virt 4207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1227 a h), ← (publicBatchWrapper86_f1228 a h), (publicBatchWrapper86_f1229 a h), kzero]
  · show bnot (row a 21).isDummy * (a (.virt 4208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1230 a h), ← (publicBatchWrapper86_f1231 a h), (publicBatchWrapper86_f1232 a h), kzero]


theorem numberAt_21 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 21).isDummy * ((row a 21).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 21 71) = bnot (row a 21).isDummy := by rw [(publicBatchWrapper86_f261 a h), dummyWireEq_21 a h]
  show bnot (row a 21).isDummy * (a (.virt 4209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1233 a h), ← (publicBatchWrapper86_f1234 a h), (publicBatchWrapper86_f1235 a h), kzero]


theorem countAt_21 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 21).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 4202)).val = 32
  rw [(publicBatchWrapper86_f21 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_22 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 24 35) = (row a 22).isDummy := by
  rw [(publicBatchWrapper86_f268 a h), (publicBatchWrapper86_f266 a h), (publicBatchWrapper86_f267 a h)]; rfl


theorem dummyAt_22 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 22) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f262 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f263 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f264 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f265 a h); rw [kzero] at e; exact e


theorem assetAt_22 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 22).isDummy * ((row a 22).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 27) = bnot (row a 22).isDummy := by rw [(publicBatchWrapper86_f269 a h), dummyWireEq_22 a h]
  show bnot (row a 22).isDummy * (a (.virt 4403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1236 a h), ← (publicBatchWrapper86_f1237 a h), (publicBatchWrapper86_f1238 a h), kzero]


theorem feeAt_22 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 22).isDummy * ((row a 22).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 27) = bnot (row a 22).isDummy := by rw [(publicBatchWrapper86_f269 a h), dummyWireEq_22 a h]
  show bnot (row a 22).isDummy * (a (.virt 4404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1239 a h), ← (publicBatchWrapper86_f1240 a h), (publicBatchWrapper86_f1241 a h), kzero]


theorem blockAt_22 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 22).isDummy * ((row a 22).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 27) = bnot (row a 22).isDummy := by rw [(publicBatchWrapper86_f269 a h), dummyWireEq_22 a h]
  intro j; fin_cases j
  · show bnot (row a 22).isDummy * (a (.virt 4405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1242 a h), ← (publicBatchWrapper86_f1243 a h), (publicBatchWrapper86_f1244 a h), kzero]
  · show bnot (row a 22).isDummy * (a (.virt 4406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1245 a h), ← (publicBatchWrapper86_f1246 a h), (publicBatchWrapper86_f1247 a h), kzero]
  · show bnot (row a 22).isDummy * (a (.virt 4407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1248 a h), ← (publicBatchWrapper86_f1249 a h), (publicBatchWrapper86_f1250 a h), kzero]
  · show bnot (row a 22).isDummy * (a (.virt 4408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1251 a h), ← (publicBatchWrapper86_f1252 a h), (publicBatchWrapper86_f1253 a h), kzero]


theorem numberAt_22 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 22).isDummy * ((row a 22).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 27) = bnot (row a 22).isDummy := by rw [(publicBatchWrapper86_f269 a h), dummyWireEq_22 a h]
  show bnot (row a 22).isDummy * (a (.virt 4409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1254 a h), ← (publicBatchWrapper86_f1255 a h), (publicBatchWrapper86_f1256 a h), kzero]


theorem countAt_22 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 22).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 4402)).val = 32
  rw [(publicBatchWrapper86_f22 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_23 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 24 79) = (row a 23).isDummy := by
  rw [(publicBatchWrapper86_f276 a h), (publicBatchWrapper86_f274 a h), (publicBatchWrapper86_f275 a h)]; rfl


theorem dummyAt_23 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 23) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f270 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f271 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f272 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f273 a h); rw [kzero] at e; exact e


theorem assetAt_23 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 23).isDummy * ((row a 23).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 63) = bnot (row a 23).isDummy := by rw [(publicBatchWrapper86_f277 a h), dummyWireEq_23 a h]
  show bnot (row a 23).isDummy * (a (.virt 4603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1257 a h), ← (publicBatchWrapper86_f1258 a h), (publicBatchWrapper86_f1259 a h), kzero]


theorem feeAt_23 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 23).isDummy * ((row a 23).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 63) = bnot (row a 23).isDummy := by rw [(publicBatchWrapper86_f277 a h), dummyWireEq_23 a h]
  show bnot (row a 23).isDummy * (a (.virt 4604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1260 a h), ← (publicBatchWrapper86_f1261 a h), (publicBatchWrapper86_f1262 a h), kzero]


theorem blockAt_23 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 23).isDummy * ((row a 23).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 63) = bnot (row a 23).isDummy := by rw [(publicBatchWrapper86_f277 a h), dummyWireEq_23 a h]
  intro j; fin_cases j
  · show bnot (row a 23).isDummy * (a (.virt 4605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1263 a h), ← (publicBatchWrapper86_f1264 a h), (publicBatchWrapper86_f1265 a h), kzero]
  · show bnot (row a 23).isDummy * (a (.virt 4606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1266 a h), ← (publicBatchWrapper86_f1267 a h), (publicBatchWrapper86_f1268 a h), kzero]
  · show bnot (row a 23).isDummy * (a (.virt 4607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1269 a h), ← (publicBatchWrapper86_f1270 a h), (publicBatchWrapper86_f1271 a h), kzero]
  · show bnot (row a 23).isDummy * (a (.virt 4608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1272 a h), ← (publicBatchWrapper86_f1273 a h), (publicBatchWrapper86_f1274 a h), kzero]


theorem numberAt_23 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 23).isDummy * ((row a 23).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 23 63) = bnot (row a 23).isDummy := by rw [(publicBatchWrapper86_f277 a h), dummyWireEq_23 a h]
  show bnot (row a 23).isDummy * (a (.virt 4609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1275 a h), ← (publicBatchWrapper86_f1276 a h), (publicBatchWrapper86_f1277 a h), kzero]


theorem countAt_23 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 23).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 4602)).val = 32
  rw [(publicBatchWrapper86_f23 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_24 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 25 43) = (row a 24).isDummy := by
  rw [(publicBatchWrapper86_f284 a h), (publicBatchWrapper86_f282 a h), (publicBatchWrapper86_f283 a h)]; rfl


theorem dummyAt_24 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 24) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f278 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f279 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f280 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f281 a h); rw [kzero] at e; exact e


theorem assetAt_24 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 24).isDummy * ((row a 24).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 19) = bnot (row a 24).isDummy := by rw [(publicBatchWrapper86_f285 a h), dummyWireEq_24 a h]
  show bnot (row a 24).isDummy * (a (.virt 4803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1278 a h), ← (publicBatchWrapper86_f1279 a h), (publicBatchWrapper86_f1280 a h), kzero]


theorem feeAt_24 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 24).isDummy * ((row a 24).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 19) = bnot (row a 24).isDummy := by rw [(publicBatchWrapper86_f285 a h), dummyWireEq_24 a h]
  show bnot (row a 24).isDummy * (a (.virt 4804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1281 a h), ← (publicBatchWrapper86_f1282 a h), (publicBatchWrapper86_f1283 a h), kzero]


theorem blockAt_24 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 24).isDummy * ((row a 24).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 19) = bnot (row a 24).isDummy := by rw [(publicBatchWrapper86_f285 a h), dummyWireEq_24 a h]
  intro j; fin_cases j
  · show bnot (row a 24).isDummy * (a (.virt 4805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1284 a h), ← (publicBatchWrapper86_f1285 a h), (publicBatchWrapper86_f1286 a h), kzero]
  · show bnot (row a 24).isDummy * (a (.virt 4806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1287 a h), ← (publicBatchWrapper86_f1288 a h), (publicBatchWrapper86_f1289 a h), kzero]
  · show bnot (row a 24).isDummy * (a (.virt 4807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1290 a h), ← (publicBatchWrapper86_f1291 a h), (publicBatchWrapper86_f1292 a h), kzero]
  · show bnot (row a 24).isDummy * (a (.virt 4808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1293 a h), ← (publicBatchWrapper86_f1294 a h), (publicBatchWrapper86_f1295 a h), kzero]


theorem numberAt_24 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 24).isDummy * ((row a 24).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 19) = bnot (row a 24).isDummy := by rw [(publicBatchWrapper86_f285 a h), dummyWireEq_24 a h]
  show bnot (row a 24).isDummy * (a (.virt 4809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1296 a h), ← (publicBatchWrapper86_f1297 a h), (publicBatchWrapper86_f1298 a h), kzero]


theorem countAt_24 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 24).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 4802)).val = 32
  rw [(publicBatchWrapper86_f24 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_25 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 27 7) = (row a 25).isDummy := by
  rw [(publicBatchWrapper86_f292 a h), (publicBatchWrapper86_f290 a h), (publicBatchWrapper86_f291 a h)]; rfl


theorem dummyAt_25 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 25) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f286 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f287 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f288 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f289 a h); rw [kzero] at e; exact e


theorem assetAt_25 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 25).isDummy * ((row a 25).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 55) = bnot (row a 25).isDummy := by rw [(publicBatchWrapper86_f293 a h), dummyWireEq_25 a h]
  show bnot (row a 25).isDummy * (a (.virt 5003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1299 a h), ← (publicBatchWrapper86_f1300 a h), (publicBatchWrapper86_f1301 a h), kzero]


theorem feeAt_25 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 25).isDummy * ((row a 25).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 55) = bnot (row a 25).isDummy := by rw [(publicBatchWrapper86_f293 a h), dummyWireEq_25 a h]
  show bnot (row a 25).isDummy * (a (.virt 5004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1302 a h), ← (publicBatchWrapper86_f1303 a h), (publicBatchWrapper86_f1304 a h), kzero]


theorem blockAt_25 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 25).isDummy * ((row a 25).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 55) = bnot (row a 25).isDummy := by rw [(publicBatchWrapper86_f293 a h), dummyWireEq_25 a h]
  intro j; fin_cases j
  · show bnot (row a 25).isDummy * (a (.virt 5005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1305 a h), ← (publicBatchWrapper86_f1306 a h), (publicBatchWrapper86_f1307 a h), kzero]
  · show bnot (row a 25).isDummy * (a (.virt 5006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1308 a h), ← (publicBatchWrapper86_f1309 a h), (publicBatchWrapper86_f1310 a h), kzero]
  · show bnot (row a 25).isDummy * (a (.virt 5007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1311 a h), ← (publicBatchWrapper86_f1312 a h), (publicBatchWrapper86_f1313 a h), kzero]
  · show bnot (row a 25).isDummy * (a (.virt 5008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1314 a h), ← (publicBatchWrapper86_f1315 a h), (publicBatchWrapper86_f1316 a h), kzero]


theorem numberAt_25 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 25).isDummy * ((row a 25).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 26 55) = bnot (row a 25).isDummy := by rw [(publicBatchWrapper86_f293 a h), dummyWireEq_25 a h]
  show bnot (row a 25).isDummy * (a (.virt 5009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1317 a h), ← (publicBatchWrapper86_f1318 a h), (publicBatchWrapper86_f1319 a h), kzero]


theorem countAt_25 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 25).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 5002)).val = 32
  rw [(publicBatchWrapper86_f25 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_26 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 27 51) = (row a 26).isDummy := by
  rw [(publicBatchWrapper86_f300 a h), (publicBatchWrapper86_f298 a h), (publicBatchWrapper86_f299 a h)]; rfl


theorem dummyAt_26 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 26) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f294 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f295 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f296 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f297 a h); rw [kzero] at e; exact e


theorem assetAt_26 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 26).isDummy * ((row a 26).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 11) = bnot (row a 26).isDummy := by rw [(publicBatchWrapper86_f301 a h), dummyWireEq_26 a h]
  show bnot (row a 26).isDummy * (a (.virt 5203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1320 a h), ← (publicBatchWrapper86_f1321 a h), (publicBatchWrapper86_f1322 a h), kzero]


theorem feeAt_26 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 26).isDummy * ((row a 26).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 11) = bnot (row a 26).isDummy := by rw [(publicBatchWrapper86_f301 a h), dummyWireEq_26 a h]
  show bnot (row a 26).isDummy * (a (.virt 5204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1323 a h), ← (publicBatchWrapper86_f1324 a h), (publicBatchWrapper86_f1325 a h), kzero]


theorem blockAt_26 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 26).isDummy * ((row a 26).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 11) = bnot (row a 26).isDummy := by rw [(publicBatchWrapper86_f301 a h), dummyWireEq_26 a h]
  intro j; fin_cases j
  · show bnot (row a 26).isDummy * (a (.virt 5205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1326 a h), ← (publicBatchWrapper86_f1327 a h), (publicBatchWrapper86_f1328 a h), kzero]
  · show bnot (row a 26).isDummy * (a (.virt 5206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1329 a h), ← (publicBatchWrapper86_f1330 a h), (publicBatchWrapper86_f1331 a h), kzero]
  · show bnot (row a 26).isDummy * (a (.virt 5207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1332 a h), ← (publicBatchWrapper86_f1333 a h), (publicBatchWrapper86_f1334 a h), kzero]
  · show bnot (row a 26).isDummy * (a (.virt 5208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1335 a h), ← (publicBatchWrapper86_f1336 a h), (publicBatchWrapper86_f1337 a h), kzero]


theorem numberAt_26 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 26).isDummy * ((row a 26).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 11) = bnot (row a 26).isDummy := by rw [(publicBatchWrapper86_f301 a h), dummyWireEq_26 a h]
  show bnot (row a 26).isDummy * (a (.virt 5209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1338 a h), ← (publicBatchWrapper86_f1339 a h), (publicBatchWrapper86_f1340 a h), kzero]


theorem countAt_26 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 26).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 5202)).val = 32
  rw [(publicBatchWrapper86_f26 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_27 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 29 15) = (row a 27).isDummy := by
  rw [(publicBatchWrapper86_f308 a h), (publicBatchWrapper86_f306 a h), (publicBatchWrapper86_f307 a h)]; rfl


theorem dummyAt_27 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 27) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f302 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f303 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f304 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f305 a h); rw [kzero] at e; exact e


theorem assetAt_27 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 27).isDummy * ((row a 27).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 47) = bnot (row a 27).isDummy := by rw [(publicBatchWrapper86_f309 a h), dummyWireEq_27 a h]
  show bnot (row a 27).isDummy * (a (.virt 5403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1341 a h), ← (publicBatchWrapper86_f1342 a h), (publicBatchWrapper86_f1343 a h), kzero]


theorem feeAt_27 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 27).isDummy * ((row a 27).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 47) = bnot (row a 27).isDummy := by rw [(publicBatchWrapper86_f309 a h), dummyWireEq_27 a h]
  show bnot (row a 27).isDummy * (a (.virt 5404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1344 a h), ← (publicBatchWrapper86_f1345 a h), (publicBatchWrapper86_f1346 a h), kzero]


theorem blockAt_27 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 27).isDummy * ((row a 27).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 47) = bnot (row a 27).isDummy := by rw [(publicBatchWrapper86_f309 a h), dummyWireEq_27 a h]
  intro j; fin_cases j
  · show bnot (row a 27).isDummy * (a (.virt 5405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1347 a h), ← (publicBatchWrapper86_f1348 a h), (publicBatchWrapper86_f1349 a h), kzero]
  · show bnot (row a 27).isDummy * (a (.virt 5406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1350 a h), ← (publicBatchWrapper86_f1351 a h), (publicBatchWrapper86_f1352 a h), kzero]
  · show bnot (row a 27).isDummy * (a (.virt 5407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1353 a h), ← (publicBatchWrapper86_f1354 a h), (publicBatchWrapper86_f1355 a h), kzero]
  · show bnot (row a 27).isDummy * (a (.virt 5408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1356 a h), ← (publicBatchWrapper86_f1357 a h), (publicBatchWrapper86_f1358 a h), kzero]


theorem numberAt_27 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 27).isDummy * ((row a 27).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 28 47) = bnot (row a 27).isDummy := by rw [(publicBatchWrapper86_f309 a h), dummyWireEq_27 a h]
  show bnot (row a 27).isDummy * (a (.virt 5409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1359 a h), ← (publicBatchWrapper86_f1360 a h), (publicBatchWrapper86_f1361 a h), kzero]


theorem countAt_27 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 27).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 5402)).val = 32
  rw [(publicBatchWrapper86_f27 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_28 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 29 59) = (row a 28).isDummy := by
  rw [(publicBatchWrapper86_f316 a h), (publicBatchWrapper86_f314 a h), (publicBatchWrapper86_f315 a h)]; rfl


theorem dummyAt_28 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 28) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f310 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f311 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f312 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f313 a h); rw [kzero] at e; exact e


theorem assetAt_28 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 28).isDummy * ((row a 28).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 3) = bnot (row a 28).isDummy := by rw [(publicBatchWrapper86_f317 a h), dummyWireEq_28 a h]
  show bnot (row a 28).isDummy * (a (.virt 5603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1362 a h), ← (publicBatchWrapper86_f1363 a h), (publicBatchWrapper86_f1364 a h), kzero]


theorem feeAt_28 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 28).isDummy * ((row a 28).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 3) = bnot (row a 28).isDummy := by rw [(publicBatchWrapper86_f317 a h), dummyWireEq_28 a h]
  show bnot (row a 28).isDummy * (a (.virt 5604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1365 a h), ← (publicBatchWrapper86_f1366 a h), (publicBatchWrapper86_f1367 a h), kzero]


theorem blockAt_28 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 28).isDummy * ((row a 28).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 3) = bnot (row a 28).isDummy := by rw [(publicBatchWrapper86_f317 a h), dummyWireEq_28 a h]
  intro j; fin_cases j
  · show bnot (row a 28).isDummy * (a (.virt 5605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1368 a h), ← (publicBatchWrapper86_f1369 a h), (publicBatchWrapper86_f1370 a h), kzero]
  · show bnot (row a 28).isDummy * (a (.virt 5606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1371 a h), ← (publicBatchWrapper86_f1372 a h), (publicBatchWrapper86_f1373 a h), kzero]
  · show bnot (row a 28).isDummy * (a (.virt 5607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1374 a h), ← (publicBatchWrapper86_f1375 a h), (publicBatchWrapper86_f1376 a h), kzero]
  · show bnot (row a 28).isDummy * (a (.virt 5608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1377 a h), ← (publicBatchWrapper86_f1378 a h), (publicBatchWrapper86_f1379 a h), kzero]


theorem numberAt_28 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 28).isDummy * ((row a 28).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 3) = bnot (row a 28).isDummy := by rw [(publicBatchWrapper86_f317 a h), dummyWireEq_28 a h]
  show bnot (row a 28).isDummy * (a (.virt 5609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1380 a h), ← (publicBatchWrapper86_f1381 a h), (publicBatchWrapper86_f1382 a h), kzero]


theorem countAt_28 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 28).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 5602)).val = 32
  rw [(publicBatchWrapper86_f28 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_29 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 31 23) = (row a 29).isDummy := by
  rw [(publicBatchWrapper86_f324 a h), (publicBatchWrapper86_f322 a h), (publicBatchWrapper86_f323 a h)]; rfl


theorem dummyAt_29 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 29) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f318 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f319 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f320 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f321 a h); rw [kzero] at e; exact e


theorem assetAt_29 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 29).isDummy * ((row a 29).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 39) = bnot (row a 29).isDummy := by rw [(publicBatchWrapper86_f325 a h), dummyWireEq_29 a h]
  show bnot (row a 29).isDummy * (a (.virt 5803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1383 a h), ← (publicBatchWrapper86_f1384 a h), (publicBatchWrapper86_f1385 a h), kzero]


theorem feeAt_29 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 29).isDummy * ((row a 29).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 39) = bnot (row a 29).isDummy := by rw [(publicBatchWrapper86_f325 a h), dummyWireEq_29 a h]
  show bnot (row a 29).isDummy * (a (.virt 5804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1386 a h), ← (publicBatchWrapper86_f1387 a h), (publicBatchWrapper86_f1388 a h), kzero]


theorem blockAt_29 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 29).isDummy * ((row a 29).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 39) = bnot (row a 29).isDummy := by rw [(publicBatchWrapper86_f325 a h), dummyWireEq_29 a h]
  intro j; fin_cases j
  · show bnot (row a 29).isDummy * (a (.virt 5805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1389 a h), ← (publicBatchWrapper86_f1390 a h), (publicBatchWrapper86_f1391 a h), kzero]
  · show bnot (row a 29).isDummy * (a (.virt 5806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1392 a h), ← (publicBatchWrapper86_f1393 a h), (publicBatchWrapper86_f1394 a h), kzero]
  · show bnot (row a 29).isDummy * (a (.virt 5807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1395 a h), ← (publicBatchWrapper86_f1396 a h), (publicBatchWrapper86_f1397 a h), kzero]
  · show bnot (row a 29).isDummy * (a (.virt 5808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1398 a h), ← (publicBatchWrapper86_f1399 a h), (publicBatchWrapper86_f1400 a h), kzero]


theorem numberAt_29 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 29).isDummy * ((row a 29).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 39) = bnot (row a 29).isDummy := by rw [(publicBatchWrapper86_f325 a h), dummyWireEq_29 a h]
  show bnot (row a 29).isDummy * (a (.virt 5809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1401 a h), ← (publicBatchWrapper86_f1402 a h), (publicBatchWrapper86_f1403 a h), kzero]


theorem countAt_29 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 29).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 5802)).val = 32
  rw [(publicBatchWrapper86_f29 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_30 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 31 67) = (row a 30).isDummy := by
  rw [(publicBatchWrapper86_f332 a h), (publicBatchWrapper86_f330 a h), (publicBatchWrapper86_f331 a h)]; rfl


theorem dummyAt_30 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 30) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f326 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f327 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f328 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f329 a h); rw [kzero] at e; exact e


theorem assetAt_30 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 30).isDummy * ((row a 30).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 75) = bnot (row a 30).isDummy := by rw [(publicBatchWrapper86_f333 a h), dummyWireEq_30 a h]
  show bnot (row a 30).isDummy * (a (.virt 6003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1404 a h), ← (publicBatchWrapper86_f1405 a h), (publicBatchWrapper86_f1406 a h), kzero]


theorem feeAt_30 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 30).isDummy * ((row a 30).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 75) = bnot (row a 30).isDummy := by rw [(publicBatchWrapper86_f333 a h), dummyWireEq_30 a h]
  show bnot (row a 30).isDummy * (a (.virt 6004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1407 a h), ← (publicBatchWrapper86_f1408 a h), (publicBatchWrapper86_f1409 a h), kzero]


theorem blockAt_30 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 30).isDummy * ((row a 30).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 75) = bnot (row a 30).isDummy := by rw [(publicBatchWrapper86_f333 a h), dummyWireEq_30 a h]
  intro j; fin_cases j
  · show bnot (row a 30).isDummy * (a (.virt 6005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1410 a h), ← (publicBatchWrapper86_f1411 a h), (publicBatchWrapper86_f1412 a h), kzero]
  · show bnot (row a 30).isDummy * (a (.virt 6006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1413 a h), ← (publicBatchWrapper86_f1414 a h), (publicBatchWrapper86_f1415 a h), kzero]
  · show bnot (row a 30).isDummy * (a (.virt 6007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1416 a h), ← (publicBatchWrapper86_f1417 a h), (publicBatchWrapper86_f1418 a h), kzero]
  · show bnot (row a 30).isDummy * (a (.virt 6008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1419 a h), ← (publicBatchWrapper86_f1420 a h), (publicBatchWrapper86_f1421 a h), kzero]


theorem numberAt_30 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 30).isDummy * ((row a 30).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 30 75) = bnot (row a 30).isDummy := by rw [(publicBatchWrapper86_f333 a h), dummyWireEq_30 a h]
  show bnot (row a 30).isDummy * (a (.virt 6009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1422 a h), ← (publicBatchWrapper86_f1423 a h), (publicBatchWrapper86_f1424 a h), kzero]


theorem countAt_30 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 30).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 6002)).val = 32
  rw [(publicBatchWrapper86_f30 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_31 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 33 31) = (row a 31).isDummy := by
  rw [(publicBatchWrapper86_f340 a h), (publicBatchWrapper86_f338 a h), (publicBatchWrapper86_f339 a h)]; rfl


theorem dummyAt_31 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 31) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f334 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f335 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f336 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f337 a h); rw [kzero] at e; exact e


theorem assetAt_31 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 31).isDummy * ((row a 31).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 31) = bnot (row a 31).isDummy := by rw [(publicBatchWrapper86_f341 a h), dummyWireEq_31 a h]
  show bnot (row a 31).isDummy * (a (.virt 6203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1425 a h), ← (publicBatchWrapper86_f1426 a h), (publicBatchWrapper86_f1427 a h), kzero]


theorem feeAt_31 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 31).isDummy * ((row a 31).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 31) = bnot (row a 31).isDummy := by rw [(publicBatchWrapper86_f341 a h), dummyWireEq_31 a h]
  show bnot (row a 31).isDummy * (a (.virt 6204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1428 a h), ← (publicBatchWrapper86_f1429 a h), (publicBatchWrapper86_f1430 a h), kzero]


theorem blockAt_31 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 31).isDummy * ((row a 31).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 31) = bnot (row a 31).isDummy := by rw [(publicBatchWrapper86_f341 a h), dummyWireEq_31 a h]
  intro j; fin_cases j
  · show bnot (row a 31).isDummy * (a (.virt 6205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1431 a h), ← (publicBatchWrapper86_f1432 a h), (publicBatchWrapper86_f1433 a h), kzero]
  · show bnot (row a 31).isDummy * (a (.virt 6206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1434 a h), ← (publicBatchWrapper86_f1435 a h), (publicBatchWrapper86_f1436 a h), kzero]
  · show bnot (row a 31).isDummy * (a (.virt 6207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1437 a h), ← (publicBatchWrapper86_f1438 a h), (publicBatchWrapper86_f1439 a h), kzero]
  · show bnot (row a 31).isDummy * (a (.virt 6208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1440 a h), ← (publicBatchWrapper86_f1441 a h), (publicBatchWrapper86_f1442 a h), kzero]


theorem numberAt_31 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 31).isDummy * ((row a 31).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 31) = bnot (row a 31).isDummy := by rw [(publicBatchWrapper86_f341 a h), dummyWireEq_31 a h]
  show bnot (row a 31).isDummy * (a (.virt 6209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1443 a h), ← (publicBatchWrapper86_f1444 a h), (publicBatchWrapper86_f1445 a h), kzero]


theorem countAt_31 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 31).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 6202)).val = 32
  rw [(publicBatchWrapper86_f31 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_32 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 33 75) = (row a 32).isDummy := by
  rw [(publicBatchWrapper86_f348 a h), (publicBatchWrapper86_f346 a h), (publicBatchWrapper86_f347 a h)]; rfl


theorem dummyAt_32 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 32) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f342 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f343 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f344 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f345 a h); rw [kzero] at e; exact e


theorem assetAt_32 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 32).isDummy * ((row a 32).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 67) = bnot (row a 32).isDummy := by rw [(publicBatchWrapper86_f349 a h), dummyWireEq_32 a h]
  show bnot (row a 32).isDummy * (a (.virt 6403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1446 a h), ← (publicBatchWrapper86_f1447 a h), (publicBatchWrapper86_f1448 a h), kzero]


theorem feeAt_32 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 32).isDummy * ((row a 32).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 67) = bnot (row a 32).isDummy := by rw [(publicBatchWrapper86_f349 a h), dummyWireEq_32 a h]
  show bnot (row a 32).isDummy * (a (.virt 6404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1449 a h), ← (publicBatchWrapper86_f1450 a h), (publicBatchWrapper86_f1451 a h), kzero]


theorem blockAt_32 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 32).isDummy * ((row a 32).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 67) = bnot (row a 32).isDummy := by rw [(publicBatchWrapper86_f349 a h), dummyWireEq_32 a h]
  intro j; fin_cases j
  · show bnot (row a 32).isDummy * (a (.virt 6405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1452 a h), ← (publicBatchWrapper86_f1453 a h), (publicBatchWrapper86_f1454 a h), kzero]
  · show bnot (row a 32).isDummy * (a (.virt 6406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1455 a h), ← (publicBatchWrapper86_f1456 a h), (publicBatchWrapper86_f1457 a h), kzero]
  · show bnot (row a 32).isDummy * (a (.virt 6407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1458 a h), ← (publicBatchWrapper86_f1459 a h), (publicBatchWrapper86_f1460 a h), kzero]
  · show bnot (row a 32).isDummy * (a (.virt 6408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1461 a h), ← (publicBatchWrapper86_f1462 a h), (publicBatchWrapper86_f1463 a h), kzero]


theorem numberAt_32 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 32).isDummy * ((row a 32).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 32 67) = bnot (row a 32).isDummy := by rw [(publicBatchWrapper86_f349 a h), dummyWireEq_32 a h]
  show bnot (row a 32).isDummy * (a (.virt 6409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1464 a h), ← (publicBatchWrapper86_f1465 a h), (publicBatchWrapper86_f1466 a h), kzero]


theorem countAt_32 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 32).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 6402)).val = 32
  rw [(publicBatchWrapper86_f32 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_33 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 34 39) = (row a 33).isDummy := by
  rw [(publicBatchWrapper86_f356 a h), (publicBatchWrapper86_f354 a h), (publicBatchWrapper86_f355 a h)]; rfl


theorem dummyAt_33 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 33) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f350 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f351 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f352 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f353 a h); rw [kzero] at e; exact e


theorem assetAt_33 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 33).isDummy * ((row a 33).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 23) = bnot (row a 33).isDummy := by rw [(publicBatchWrapper86_f357 a h), dummyWireEq_33 a h]
  show bnot (row a 33).isDummy * (a (.virt 6603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1467 a h), ← (publicBatchWrapper86_f1468 a h), (publicBatchWrapper86_f1469 a h), kzero]


theorem feeAt_33 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 33).isDummy * ((row a 33).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 23) = bnot (row a 33).isDummy := by rw [(publicBatchWrapper86_f357 a h), dummyWireEq_33 a h]
  show bnot (row a 33).isDummy * (a (.virt 6604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1470 a h), ← (publicBatchWrapper86_f1471 a h), (publicBatchWrapper86_f1472 a h), kzero]


theorem blockAt_33 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 33).isDummy * ((row a 33).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 23) = bnot (row a 33).isDummy := by rw [(publicBatchWrapper86_f357 a h), dummyWireEq_33 a h]
  intro j; fin_cases j
  · show bnot (row a 33).isDummy * (a (.virt 6605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1473 a h), ← (publicBatchWrapper86_f1474 a h), (publicBatchWrapper86_f1475 a h), kzero]
  · show bnot (row a 33).isDummy * (a (.virt 6606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1476 a h), ← (publicBatchWrapper86_f1477 a h), (publicBatchWrapper86_f1478 a h), kzero]
  · show bnot (row a 33).isDummy * (a (.virt 6607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1479 a h), ← (publicBatchWrapper86_f1480 a h), (publicBatchWrapper86_f1481 a h), kzero]
  · show bnot (row a 33).isDummy * (a (.virt 6608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1482 a h), ← (publicBatchWrapper86_f1483 a h), (publicBatchWrapper86_f1484 a h), kzero]


theorem numberAt_33 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 33).isDummy * ((row a 33).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 23) = bnot (row a 33).isDummy := by rw [(publicBatchWrapper86_f357 a h), dummyWireEq_33 a h]
  show bnot (row a 33).isDummy * (a (.virt 6609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1485 a h), ← (publicBatchWrapper86_f1486 a h), (publicBatchWrapper86_f1487 a h), kzero]


theorem countAt_33 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 33).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 6602)).val = 32
  rw [(publicBatchWrapper86_f33 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_34 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 36 3) = (row a 34).isDummy := by
  rw [(publicBatchWrapper86_f364 a h), (publicBatchWrapper86_f362 a h), (publicBatchWrapper86_f363 a h)]; rfl


theorem dummyAt_34 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 34) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f358 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f359 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f360 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f361 a h); rw [kzero] at e; exact e


theorem assetAt_34 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 34).isDummy * ((row a 34).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 59) = bnot (row a 34).isDummy := by rw [(publicBatchWrapper86_f365 a h), dummyWireEq_34 a h]
  show bnot (row a 34).isDummy * (a (.virt 6803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1488 a h), ← (publicBatchWrapper86_f1489 a h), (publicBatchWrapper86_f1490 a h), kzero]


theorem feeAt_34 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 34).isDummy * ((row a 34).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 59) = bnot (row a 34).isDummy := by rw [(publicBatchWrapper86_f365 a h), dummyWireEq_34 a h]
  show bnot (row a 34).isDummy * (a (.virt 6804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1491 a h), ← (publicBatchWrapper86_f1492 a h), (publicBatchWrapper86_f1493 a h), kzero]


theorem blockAt_34 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 34).isDummy * ((row a 34).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 59) = bnot (row a 34).isDummy := by rw [(publicBatchWrapper86_f365 a h), dummyWireEq_34 a h]
  intro j; fin_cases j
  · show bnot (row a 34).isDummy * (a (.virt 6805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1494 a h), ← (publicBatchWrapper86_f1495 a h), (publicBatchWrapper86_f1496 a h), kzero]
  · show bnot (row a 34).isDummy * (a (.virt 6806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1497 a h), ← (publicBatchWrapper86_f1498 a h), (publicBatchWrapper86_f1499 a h), kzero]
  · show bnot (row a 34).isDummy * (a (.virt 6807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1500 a h), ← (publicBatchWrapper86_f1501 a h), (publicBatchWrapper86_f1502 a h), kzero]
  · show bnot (row a 34).isDummy * (a (.virt 6808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1503 a h), ← (publicBatchWrapper86_f1504 a h), (publicBatchWrapper86_f1505 a h), kzero]


theorem numberAt_34 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 34).isDummy * ((row a 34).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 35 59) = bnot (row a 34).isDummy := by rw [(publicBatchWrapper86_f365 a h), dummyWireEq_34 a h]
  show bnot (row a 34).isDummy * (a (.virt 6809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1506 a h), ← (publicBatchWrapper86_f1507 a h), (publicBatchWrapper86_f1508 a h), kzero]


theorem countAt_34 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 34).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 6802)).val = 32
  rw [(publicBatchWrapper86_f34 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_35 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 36 47) = (row a 35).isDummy := by
  rw [(publicBatchWrapper86_f372 a h), (publicBatchWrapper86_f370 a h), (publicBatchWrapper86_f371 a h)]; rfl


theorem dummyAt_35 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 35) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f366 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f367 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f368 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f369 a h); rw [kzero] at e; exact e


theorem assetAt_35 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 35).isDummy * ((row a 35).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 15) = bnot (row a 35).isDummy := by rw [(publicBatchWrapper86_f373 a h), dummyWireEq_35 a h]
  show bnot (row a 35).isDummy * (a (.virt 7003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1509 a h), ← (publicBatchWrapper86_f1510 a h), (publicBatchWrapper86_f1511 a h), kzero]


theorem feeAt_35 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 35).isDummy * ((row a 35).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 15) = bnot (row a 35).isDummy := by rw [(publicBatchWrapper86_f373 a h), dummyWireEq_35 a h]
  show bnot (row a 35).isDummy * (a (.virt 7004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1512 a h), ← (publicBatchWrapper86_f1513 a h), (publicBatchWrapper86_f1514 a h), kzero]


theorem blockAt_35 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 35).isDummy * ((row a 35).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 15) = bnot (row a 35).isDummy := by rw [(publicBatchWrapper86_f373 a h), dummyWireEq_35 a h]
  intro j; fin_cases j
  · show bnot (row a 35).isDummy * (a (.virt 7005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1515 a h), ← (publicBatchWrapper86_f1516 a h), (publicBatchWrapper86_f1517 a h), kzero]
  · show bnot (row a 35).isDummy * (a (.virt 7006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1518 a h), ← (publicBatchWrapper86_f1519 a h), (publicBatchWrapper86_f1520 a h), kzero]
  · show bnot (row a 35).isDummy * (a (.virt 7007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1521 a h), ← (publicBatchWrapper86_f1522 a h), (publicBatchWrapper86_f1523 a h), kzero]
  · show bnot (row a 35).isDummy * (a (.virt 7008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1524 a h), ← (publicBatchWrapper86_f1525 a h), (publicBatchWrapper86_f1526 a h), kzero]


theorem numberAt_35 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 35).isDummy * ((row a 35).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 15) = bnot (row a 35).isDummy := by rw [(publicBatchWrapper86_f373 a h), dummyWireEq_35 a h]
  show bnot (row a 35).isDummy * (a (.virt 7009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1527 a h), ← (publicBatchWrapper86_f1528 a h), (publicBatchWrapper86_f1529 a h), kzero]


theorem countAt_35 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 35).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 7002)).val = 32
  rw [(publicBatchWrapper86_f35 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_36 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 38 11) = (row a 36).isDummy := by
  rw [(publicBatchWrapper86_f380 a h), (publicBatchWrapper86_f378 a h), (publicBatchWrapper86_f379 a h)]; rfl


theorem dummyAt_36 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 36) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f374 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f375 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f376 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f377 a h); rw [kzero] at e; exact e


theorem assetAt_36 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 36).isDummy * ((row a 36).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 51) = bnot (row a 36).isDummy := by rw [(publicBatchWrapper86_f381 a h), dummyWireEq_36 a h]
  show bnot (row a 36).isDummy * (a (.virt 7203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1530 a h), ← (publicBatchWrapper86_f1531 a h), (publicBatchWrapper86_f1532 a h), kzero]


theorem feeAt_36 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 36).isDummy * ((row a 36).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 51) = bnot (row a 36).isDummy := by rw [(publicBatchWrapper86_f381 a h), dummyWireEq_36 a h]
  show bnot (row a 36).isDummy * (a (.virt 7204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1533 a h), ← (publicBatchWrapper86_f1534 a h), (publicBatchWrapper86_f1535 a h), kzero]


theorem blockAt_36 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 36).isDummy * ((row a 36).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 51) = bnot (row a 36).isDummy := by rw [(publicBatchWrapper86_f381 a h), dummyWireEq_36 a h]
  intro j; fin_cases j
  · show bnot (row a 36).isDummy * (a (.virt 7205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1536 a h), ← (publicBatchWrapper86_f1537 a h), (publicBatchWrapper86_f1538 a h), kzero]
  · show bnot (row a 36).isDummy * (a (.virt 7206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1539 a h), ← (publicBatchWrapper86_f1540 a h), (publicBatchWrapper86_f1541 a h), kzero]
  · show bnot (row a 36).isDummy * (a (.virt 7207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1542 a h), ← (publicBatchWrapper86_f1543 a h), (publicBatchWrapper86_f1544 a h), kzero]
  · show bnot (row a 36).isDummy * (a (.virt 7208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1545 a h), ← (publicBatchWrapper86_f1546 a h), (publicBatchWrapper86_f1547 a h), kzero]


theorem numberAt_36 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 36).isDummy * ((row a 36).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 37 51) = bnot (row a 36).isDummy := by rw [(publicBatchWrapper86_f381 a h), dummyWireEq_36 a h]
  show bnot (row a 36).isDummy * (a (.virt 7209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1548 a h), ← (publicBatchWrapper86_f1549 a h), (publicBatchWrapper86_f1550 a h), kzero]


theorem countAt_36 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 36).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 7202)).val = 32
  rw [(publicBatchWrapper86_f36 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_37 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 38 55) = (row a 37).isDummy := by
  rw [(publicBatchWrapper86_f388 a h), (publicBatchWrapper86_f386 a h), (publicBatchWrapper86_f387 a h)]; rfl


theorem dummyAt_37 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 37) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f382 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f383 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f384 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f385 a h); rw [kzero] at e; exact e


theorem assetAt_37 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 37).isDummy * ((row a 37).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 7) = bnot (row a 37).isDummy := by rw [(publicBatchWrapper86_f389 a h), dummyWireEq_37 a h]
  show bnot (row a 37).isDummy * (a (.virt 7403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1551 a h), ← (publicBatchWrapper86_f1552 a h), (publicBatchWrapper86_f1553 a h), kzero]


theorem feeAt_37 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 37).isDummy * ((row a 37).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 7) = bnot (row a 37).isDummy := by rw [(publicBatchWrapper86_f389 a h), dummyWireEq_37 a h]
  show bnot (row a 37).isDummy * (a (.virt 7404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1554 a h), ← (publicBatchWrapper86_f1555 a h), (publicBatchWrapper86_f1556 a h), kzero]


theorem blockAt_37 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 37).isDummy * ((row a 37).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 7) = bnot (row a 37).isDummy := by rw [(publicBatchWrapper86_f389 a h), dummyWireEq_37 a h]
  intro j; fin_cases j
  · show bnot (row a 37).isDummy * (a (.virt 7405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1557 a h), ← (publicBatchWrapper86_f1558 a h), (publicBatchWrapper86_f1559 a h), kzero]
  · show bnot (row a 37).isDummy * (a (.virt 7406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1560 a h), ← (publicBatchWrapper86_f1561 a h), (publicBatchWrapper86_f1562 a h), kzero]
  · show bnot (row a 37).isDummy * (a (.virt 7407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1563 a h), ← (publicBatchWrapper86_f1564 a h), (publicBatchWrapper86_f1565 a h), kzero]
  · show bnot (row a 37).isDummy * (a (.virt 7408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1566 a h), ← (publicBatchWrapper86_f1567 a h), (publicBatchWrapper86_f1568 a h), kzero]


theorem numberAt_37 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 37).isDummy * ((row a 37).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 7) = bnot (row a 37).isDummy := by rw [(publicBatchWrapper86_f389 a h), dummyWireEq_37 a h]
  show bnot (row a 37).isDummy * (a (.virt 7409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1569 a h), ← (publicBatchWrapper86_f1570 a h), (publicBatchWrapper86_f1571 a h), kzero]


theorem countAt_37 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 37).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 7402)).val = 32
  rw [(publicBatchWrapper86_f37 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_38 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 40 19) = (row a 38).isDummy := by
  rw [(publicBatchWrapper86_f396 a h), (publicBatchWrapper86_f394 a h), (publicBatchWrapper86_f395 a h)]; rfl


theorem dummyAt_38 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 38) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f390 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f391 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f392 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f393 a h); rw [kzero] at e; exact e


theorem assetAt_38 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 38).isDummy * ((row a 38).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 43) = bnot (row a 38).isDummy := by rw [(publicBatchWrapper86_f397 a h), dummyWireEq_38 a h]
  show bnot (row a 38).isDummy * (a (.virt 7603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1572 a h), ← (publicBatchWrapper86_f1573 a h), (publicBatchWrapper86_f1574 a h), kzero]


theorem feeAt_38 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 38).isDummy * ((row a 38).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 43) = bnot (row a 38).isDummy := by rw [(publicBatchWrapper86_f397 a h), dummyWireEq_38 a h]
  show bnot (row a 38).isDummy * (a (.virt 7604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1575 a h), ← (publicBatchWrapper86_f1576 a h), (publicBatchWrapper86_f1577 a h), kzero]


theorem blockAt_38 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 38).isDummy * ((row a 38).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 43) = bnot (row a 38).isDummy := by rw [(publicBatchWrapper86_f397 a h), dummyWireEq_38 a h]
  intro j; fin_cases j
  · show bnot (row a 38).isDummy * (a (.virt 7605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1578 a h), ← (publicBatchWrapper86_f1579 a h), (publicBatchWrapper86_f1580 a h), kzero]
  · show bnot (row a 38).isDummy * (a (.virt 7606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1581 a h), ← (publicBatchWrapper86_f1582 a h), (publicBatchWrapper86_f1583 a h), kzero]
  · show bnot (row a 38).isDummy * (a (.virt 7607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1584 a h), ← (publicBatchWrapper86_f1585 a h), (publicBatchWrapper86_f1586 a h), kzero]
  · show bnot (row a 38).isDummy * (a (.virt 7608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1587 a h), ← (publicBatchWrapper86_f1588 a h), (publicBatchWrapper86_f1589 a h), kzero]


theorem numberAt_38 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 38).isDummy * ((row a 38).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 43) = bnot (row a 38).isDummy := by rw [(publicBatchWrapper86_f397 a h), dummyWireEq_38 a h]
  show bnot (row a 38).isDummy * (a (.virt 7609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1590 a h), ← (publicBatchWrapper86_f1591 a h), (publicBatchWrapper86_f1592 a h), kzero]


theorem countAt_38 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 38).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 7602)).val = 32
  rw [(publicBatchWrapper86_f38 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_39 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 40 63) = (row a 39).isDummy := by
  rw [(publicBatchWrapper86_f404 a h), (publicBatchWrapper86_f402 a h), (publicBatchWrapper86_f403 a h)]; rfl


theorem dummyAt_39 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 39) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f398 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f399 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f400 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f401 a h); rw [kzero] at e; exact e


theorem assetAt_39 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 39).isDummy * ((row a 39).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 79) = bnot (row a 39).isDummy := by rw [(publicBatchWrapper86_f405 a h), dummyWireEq_39 a h]
  show bnot (row a 39).isDummy * (a (.virt 7803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1593 a h), ← (publicBatchWrapper86_f1594 a h), (publicBatchWrapper86_f1595 a h), kzero]


theorem feeAt_39 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 39).isDummy * ((row a 39).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 79) = bnot (row a 39).isDummy := by rw [(publicBatchWrapper86_f405 a h), dummyWireEq_39 a h]
  show bnot (row a 39).isDummy * (a (.virt 7804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1596 a h), ← (publicBatchWrapper86_f1597 a h), (publicBatchWrapper86_f1598 a h), kzero]


theorem blockAt_39 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 39).isDummy * ((row a 39).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 79) = bnot (row a 39).isDummy := by rw [(publicBatchWrapper86_f405 a h), dummyWireEq_39 a h]
  intro j; fin_cases j
  · show bnot (row a 39).isDummy * (a (.virt 7805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1599 a h), ← (publicBatchWrapper86_f1600 a h), (publicBatchWrapper86_f1601 a h), kzero]
  · show bnot (row a 39).isDummy * (a (.virt 7806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1602 a h), ← (publicBatchWrapper86_f1603 a h), (publicBatchWrapper86_f1604 a h), kzero]
  · show bnot (row a 39).isDummy * (a (.virt 7807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1605 a h), ← (publicBatchWrapper86_f1606 a h), (publicBatchWrapper86_f1607 a h), kzero]
  · show bnot (row a 39).isDummy * (a (.virt 7808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1608 a h), ← (publicBatchWrapper86_f1609 a h), (publicBatchWrapper86_f1610 a h), kzero]


theorem numberAt_39 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 39).isDummy * ((row a 39).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 39 79) = bnot (row a 39).isDummy := by rw [(publicBatchWrapper86_f405 a h), dummyWireEq_39 a h]
  show bnot (row a 39).isDummy * (a (.virt 7809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1611 a h), ← (publicBatchWrapper86_f1612 a h), (publicBatchWrapper86_f1613 a h), kzero]


theorem countAt_39 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 39).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 7802)).val = 32
  rw [(publicBatchWrapper86_f39 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_40 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 42 27) = (row a 40).isDummy := by
  rw [(publicBatchWrapper86_f412 a h), (publicBatchWrapper86_f410 a h), (publicBatchWrapper86_f411 a h)]; rfl


theorem dummyAt_40 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 40) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f406 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f407 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f408 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f409 a h); rw [kzero] at e; exact e


theorem assetAt_40 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 40).isDummy * ((row a 40).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 35) = bnot (row a 40).isDummy := by rw [(publicBatchWrapper86_f413 a h), dummyWireEq_40 a h]
  show bnot (row a 40).isDummy * (a (.virt 8003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1614 a h), ← (publicBatchWrapper86_f1615 a h), (publicBatchWrapper86_f1616 a h), kzero]


theorem feeAt_40 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 40).isDummy * ((row a 40).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 35) = bnot (row a 40).isDummy := by rw [(publicBatchWrapper86_f413 a h), dummyWireEq_40 a h]
  show bnot (row a 40).isDummy * (a (.virt 8004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1617 a h), ← (publicBatchWrapper86_f1618 a h), (publicBatchWrapper86_f1619 a h), kzero]


theorem blockAt_40 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 40).isDummy * ((row a 40).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 35) = bnot (row a 40).isDummy := by rw [(publicBatchWrapper86_f413 a h), dummyWireEq_40 a h]
  intro j; fin_cases j
  · show bnot (row a 40).isDummy * (a (.virt 8005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1620 a h), ← (publicBatchWrapper86_f1621 a h), (publicBatchWrapper86_f1622 a h), kzero]
  · show bnot (row a 40).isDummy * (a (.virt 8006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1623 a h), ← (publicBatchWrapper86_f1624 a h), (publicBatchWrapper86_f1625 a h), kzero]
  · show bnot (row a 40).isDummy * (a (.virt 8007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1626 a h), ← (publicBatchWrapper86_f1627 a h), (publicBatchWrapper86_f1628 a h), kzero]
  · show bnot (row a 40).isDummy * (a (.virt 8008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1629 a h), ← (publicBatchWrapper86_f1630 a h), (publicBatchWrapper86_f1631 a h), kzero]


theorem numberAt_40 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 40).isDummy * ((row a 40).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 35) = bnot (row a 40).isDummy := by rw [(publicBatchWrapper86_f413 a h), dummyWireEq_40 a h]
  show bnot (row a 40).isDummy * (a (.virt 8009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1632 a h), ← (publicBatchWrapper86_f1633 a h), (publicBatchWrapper86_f1634 a h), kzero]


theorem countAt_40 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 40).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 8002)).val = 32
  rw [(publicBatchWrapper86_f40 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_41 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 42 71) = (row a 41).isDummy := by
  rw [(publicBatchWrapper86_f420 a h), (publicBatchWrapper86_f418 a h), (publicBatchWrapper86_f419 a h)]; rfl


theorem dummyAt_41 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 41) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f414 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f415 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f416 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f417 a h); rw [kzero] at e; exact e


theorem assetAt_41 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 41).isDummy * ((row a 41).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 71) = bnot (row a 41).isDummy := by rw [(publicBatchWrapper86_f421 a h), dummyWireEq_41 a h]
  show bnot (row a 41).isDummy * (a (.virt 8203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1635 a h), ← (publicBatchWrapper86_f1636 a h), (publicBatchWrapper86_f1637 a h), kzero]


theorem feeAt_41 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 41).isDummy * ((row a 41).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 71) = bnot (row a 41).isDummy := by rw [(publicBatchWrapper86_f421 a h), dummyWireEq_41 a h]
  show bnot (row a 41).isDummy * (a (.virt 8204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1638 a h), ← (publicBatchWrapper86_f1639 a h), (publicBatchWrapper86_f1640 a h), kzero]


theorem blockAt_41 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 41).isDummy * ((row a 41).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 71) = bnot (row a 41).isDummy := by rw [(publicBatchWrapper86_f421 a h), dummyWireEq_41 a h]
  intro j; fin_cases j
  · show bnot (row a 41).isDummy * (a (.virt 8205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1641 a h), ← (publicBatchWrapper86_f1642 a h), (publicBatchWrapper86_f1643 a h), kzero]
  · show bnot (row a 41).isDummy * (a (.virt 8206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1644 a h), ← (publicBatchWrapper86_f1645 a h), (publicBatchWrapper86_f1646 a h), kzero]
  · show bnot (row a 41).isDummy * (a (.virt 8207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1647 a h), ← (publicBatchWrapper86_f1648 a h), (publicBatchWrapper86_f1649 a h), kzero]
  · show bnot (row a 41).isDummy * (a (.virt 8208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1650 a h), ← (publicBatchWrapper86_f1651 a h), (publicBatchWrapper86_f1652 a h), kzero]


theorem numberAt_41 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 41).isDummy * ((row a 41).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 41 71) = bnot (row a 41).isDummy := by rw [(publicBatchWrapper86_f421 a h), dummyWireEq_41 a h]
  show bnot (row a 41).isDummy * (a (.virt 8209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1653 a h), ← (publicBatchWrapper86_f1654 a h), (publicBatchWrapper86_f1655 a h), kzero]


theorem countAt_41 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 41).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 8202)).val = 32
  rw [(publicBatchWrapper86_f41 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_42 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 44 35) = (row a 42).isDummy := by
  rw [(publicBatchWrapper86_f428 a h), (publicBatchWrapper86_f426 a h), (publicBatchWrapper86_f427 a h)]; rfl


theorem dummyAt_42 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 42) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f422 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f423 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f424 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f425 a h); rw [kzero] at e; exact e


theorem assetAt_42 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 42).isDummy * ((row a 42).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 27) = bnot (row a 42).isDummy := by rw [(publicBatchWrapper86_f429 a h), dummyWireEq_42 a h]
  show bnot (row a 42).isDummy * (a (.virt 8403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1656 a h), ← (publicBatchWrapper86_f1657 a h), (publicBatchWrapper86_f1658 a h), kzero]


theorem feeAt_42 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 42).isDummy * ((row a 42).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 27) = bnot (row a 42).isDummy := by rw [(publicBatchWrapper86_f429 a h), dummyWireEq_42 a h]
  show bnot (row a 42).isDummy * (a (.virt 8404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1659 a h), ← (publicBatchWrapper86_f1660 a h), (publicBatchWrapper86_f1661 a h), kzero]


theorem blockAt_42 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 42).isDummy * ((row a 42).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 27) = bnot (row a 42).isDummy := by rw [(publicBatchWrapper86_f429 a h), dummyWireEq_42 a h]
  intro j; fin_cases j
  · show bnot (row a 42).isDummy * (a (.virt 8405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1662 a h), ← (publicBatchWrapper86_f1663 a h), (publicBatchWrapper86_f1664 a h), kzero]
  · show bnot (row a 42).isDummy * (a (.virt 8406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1665 a h), ← (publicBatchWrapper86_f1666 a h), (publicBatchWrapper86_f1667 a h), kzero]
  · show bnot (row a 42).isDummy * (a (.virt 8407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1668 a h), ← (publicBatchWrapper86_f1669 a h), (publicBatchWrapper86_f1670 a h), kzero]
  · show bnot (row a 42).isDummy * (a (.virt 8408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1671 a h), ← (publicBatchWrapper86_f1672 a h), (publicBatchWrapper86_f1673 a h), kzero]


theorem numberAt_42 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 42).isDummy * ((row a 42).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 27) = bnot (row a 42).isDummy := by rw [(publicBatchWrapper86_f429 a h), dummyWireEq_42 a h]
  show bnot (row a 42).isDummy * (a (.virt 8409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1674 a h), ← (publicBatchWrapper86_f1675 a h), (publicBatchWrapper86_f1676 a h), kzero]


theorem countAt_42 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 42).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 8402)).val = 32
  rw [(publicBatchWrapper86_f42 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_43 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 44 79) = (row a 43).isDummy := by
  rw [(publicBatchWrapper86_f436 a h), (publicBatchWrapper86_f434 a h), (publicBatchWrapper86_f435 a h)]; rfl


theorem dummyAt_43 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 43) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f430 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f431 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f432 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f433 a h); rw [kzero] at e; exact e


theorem assetAt_43 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 43).isDummy * ((row a 43).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 63) = bnot (row a 43).isDummy := by rw [(publicBatchWrapper86_f437 a h), dummyWireEq_43 a h]
  show bnot (row a 43).isDummy * (a (.virt 8603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1677 a h), ← (publicBatchWrapper86_f1678 a h), (publicBatchWrapper86_f1679 a h), kzero]


theorem feeAt_43 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 43).isDummy * ((row a 43).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 63) = bnot (row a 43).isDummy := by rw [(publicBatchWrapper86_f437 a h), dummyWireEq_43 a h]
  show bnot (row a 43).isDummy * (a (.virt 8604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1680 a h), ← (publicBatchWrapper86_f1681 a h), (publicBatchWrapper86_f1682 a h), kzero]


theorem blockAt_43 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 43).isDummy * ((row a 43).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 63) = bnot (row a 43).isDummy := by rw [(publicBatchWrapper86_f437 a h), dummyWireEq_43 a h]
  intro j; fin_cases j
  · show bnot (row a 43).isDummy * (a (.virt 8605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1683 a h), ← (publicBatchWrapper86_f1684 a h), (publicBatchWrapper86_f1685 a h), kzero]
  · show bnot (row a 43).isDummy * (a (.virt 8606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1686 a h), ← (publicBatchWrapper86_f1687 a h), (publicBatchWrapper86_f1688 a h), kzero]
  · show bnot (row a 43).isDummy * (a (.virt 8607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1689 a h), ← (publicBatchWrapper86_f1690 a h), (publicBatchWrapper86_f1691 a h), kzero]
  · show bnot (row a 43).isDummy * (a (.virt 8608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1692 a h), ← (publicBatchWrapper86_f1693 a h), (publicBatchWrapper86_f1694 a h), kzero]


theorem numberAt_43 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 43).isDummy * ((row a 43).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 43 63) = bnot (row a 43).isDummy := by rw [(publicBatchWrapper86_f437 a h), dummyWireEq_43 a h]
  show bnot (row a 43).isDummy * (a (.virt 8609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1695 a h), ← (publicBatchWrapper86_f1696 a h), (publicBatchWrapper86_f1697 a h), kzero]


theorem countAt_43 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 43).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 8602)).val = 32
  rw [(publicBatchWrapper86_f43 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_44 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 45 43) = (row a 44).isDummy := by
  rw [(publicBatchWrapper86_f444 a h), (publicBatchWrapper86_f442 a h), (publicBatchWrapper86_f443 a h)]; rfl


theorem dummyAt_44 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 44) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f438 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f439 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f440 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f441 a h); rw [kzero] at e; exact e


theorem assetAt_44 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 44).isDummy * ((row a 44).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 19) = bnot (row a 44).isDummy := by rw [(publicBatchWrapper86_f445 a h), dummyWireEq_44 a h]
  show bnot (row a 44).isDummy * (a (.virt 8803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1698 a h), ← (publicBatchWrapper86_f1699 a h), (publicBatchWrapper86_f1700 a h), kzero]


theorem feeAt_44 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 44).isDummy * ((row a 44).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 19) = bnot (row a 44).isDummy := by rw [(publicBatchWrapper86_f445 a h), dummyWireEq_44 a h]
  show bnot (row a 44).isDummy * (a (.virt 8804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1701 a h), ← (publicBatchWrapper86_f1702 a h), (publicBatchWrapper86_f1703 a h), kzero]


theorem blockAt_44 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 44).isDummy * ((row a 44).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 19) = bnot (row a 44).isDummy := by rw [(publicBatchWrapper86_f445 a h), dummyWireEq_44 a h]
  intro j; fin_cases j
  · show bnot (row a 44).isDummy * (a (.virt 8805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1704 a h), ← (publicBatchWrapper86_f1705 a h), (publicBatchWrapper86_f1706 a h), kzero]
  · show bnot (row a 44).isDummy * (a (.virt 8806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1707 a h), ← (publicBatchWrapper86_f1708 a h), (publicBatchWrapper86_f1709 a h), kzero]
  · show bnot (row a 44).isDummy * (a (.virt 8807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1710 a h), ← (publicBatchWrapper86_f1711 a h), (publicBatchWrapper86_f1712 a h), kzero]
  · show bnot (row a 44).isDummy * (a (.virt 8808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1713 a h), ← (publicBatchWrapper86_f1714 a h), (publicBatchWrapper86_f1715 a h), kzero]


theorem numberAt_44 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 44).isDummy * ((row a 44).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 19) = bnot (row a 44).isDummy := by rw [(publicBatchWrapper86_f445 a h), dummyWireEq_44 a h]
  show bnot (row a 44).isDummy * (a (.virt 8809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1716 a h), ← (publicBatchWrapper86_f1717 a h), (publicBatchWrapper86_f1718 a h), kzero]


theorem countAt_44 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 44).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 8802)).val = 32
  rw [(publicBatchWrapper86_f44 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_45 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 47 7) = (row a 45).isDummy := by
  rw [(publicBatchWrapper86_f452 a h), (publicBatchWrapper86_f450 a h), (publicBatchWrapper86_f451 a h)]; rfl


theorem dummyAt_45 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 45) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f446 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f447 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f448 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f449 a h); rw [kzero] at e; exact e


theorem assetAt_45 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 45).isDummy * ((row a 45).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 55) = bnot (row a 45).isDummy := by rw [(publicBatchWrapper86_f453 a h), dummyWireEq_45 a h]
  show bnot (row a 45).isDummy * (a (.virt 9003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1719 a h), ← (publicBatchWrapper86_f1720 a h), (publicBatchWrapper86_f1721 a h), kzero]


theorem feeAt_45 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 45).isDummy * ((row a 45).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 55) = bnot (row a 45).isDummy := by rw [(publicBatchWrapper86_f453 a h), dummyWireEq_45 a h]
  show bnot (row a 45).isDummy * (a (.virt 9004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1722 a h), ← (publicBatchWrapper86_f1723 a h), (publicBatchWrapper86_f1724 a h), kzero]


theorem blockAt_45 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 45).isDummy * ((row a 45).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 55) = bnot (row a 45).isDummy := by rw [(publicBatchWrapper86_f453 a h), dummyWireEq_45 a h]
  intro j; fin_cases j
  · show bnot (row a 45).isDummy * (a (.virt 9005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1725 a h), ← (publicBatchWrapper86_f1726 a h), (publicBatchWrapper86_f1727 a h), kzero]
  · show bnot (row a 45).isDummy * (a (.virt 9006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1728 a h), ← (publicBatchWrapper86_f1729 a h), (publicBatchWrapper86_f1730 a h), kzero]
  · show bnot (row a 45).isDummy * (a (.virt 9007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1731 a h), ← (publicBatchWrapper86_f1732 a h), (publicBatchWrapper86_f1733 a h), kzero]
  · show bnot (row a 45).isDummy * (a (.virt 9008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1734 a h), ← (publicBatchWrapper86_f1735 a h), (publicBatchWrapper86_f1736 a h), kzero]


theorem numberAt_45 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 45).isDummy * ((row a 45).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 46 55) = bnot (row a 45).isDummy := by rw [(publicBatchWrapper86_f453 a h), dummyWireEq_45 a h]
  show bnot (row a 45).isDummy * (a (.virt 9009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1737 a h), ← (publicBatchWrapper86_f1738 a h), (publicBatchWrapper86_f1739 a h), kzero]


theorem countAt_45 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 45).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 9002)).val = 32
  rw [(publicBatchWrapper86_f45 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_46 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 47 51) = (row a 46).isDummy := by
  rw [(publicBatchWrapper86_f460 a h), (publicBatchWrapper86_f458 a h), (publicBatchWrapper86_f459 a h)]; rfl


theorem dummyAt_46 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 46) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f454 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f455 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f456 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f457 a h); rw [kzero] at e; exact e


theorem assetAt_46 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 46).isDummy * ((row a 46).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 11) = bnot (row a 46).isDummy := by rw [(publicBatchWrapper86_f461 a h), dummyWireEq_46 a h]
  show bnot (row a 46).isDummy * (a (.virt 9203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1740 a h), ← (publicBatchWrapper86_f1741 a h), (publicBatchWrapper86_f1742 a h), kzero]


theorem feeAt_46 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 46).isDummy * ((row a 46).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 11) = bnot (row a 46).isDummy := by rw [(publicBatchWrapper86_f461 a h), dummyWireEq_46 a h]
  show bnot (row a 46).isDummy * (a (.virt 9204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1743 a h), ← (publicBatchWrapper86_f1744 a h), (publicBatchWrapper86_f1745 a h), kzero]


theorem blockAt_46 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 46).isDummy * ((row a 46).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 11) = bnot (row a 46).isDummy := by rw [(publicBatchWrapper86_f461 a h), dummyWireEq_46 a h]
  intro j; fin_cases j
  · show bnot (row a 46).isDummy * (a (.virt 9205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1746 a h), ← (publicBatchWrapper86_f1747 a h), (publicBatchWrapper86_f1748 a h), kzero]
  · show bnot (row a 46).isDummy * (a (.virt 9206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1749 a h), ← (publicBatchWrapper86_f1750 a h), (publicBatchWrapper86_f1751 a h), kzero]
  · show bnot (row a 46).isDummy * (a (.virt 9207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1752 a h), ← (publicBatchWrapper86_f1753 a h), (publicBatchWrapper86_f1754 a h), kzero]
  · show bnot (row a 46).isDummy * (a (.virt 9208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1755 a h), ← (publicBatchWrapper86_f1756 a h), (publicBatchWrapper86_f1757 a h), kzero]


theorem numberAt_46 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 46).isDummy * ((row a 46).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 11) = bnot (row a 46).isDummy := by rw [(publicBatchWrapper86_f461 a h), dummyWireEq_46 a h]
  show bnot (row a 46).isDummy * (a (.virt 9209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1758 a h), ← (publicBatchWrapper86_f1759 a h), (publicBatchWrapper86_f1760 a h), kzero]


theorem countAt_46 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 46).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 9202)).val = 32
  rw [(publicBatchWrapper86_f46 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_47 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 49 15) = (row a 47).isDummy := by
  rw [(publicBatchWrapper86_f468 a h), (publicBatchWrapper86_f466 a h), (publicBatchWrapper86_f467 a h)]; rfl


theorem dummyAt_47 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 47) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f462 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f463 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f464 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f465 a h); rw [kzero] at e; exact e


theorem assetAt_47 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 47).isDummy * ((row a 47).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 47) = bnot (row a 47).isDummy := by rw [(publicBatchWrapper86_f469 a h), dummyWireEq_47 a h]
  show bnot (row a 47).isDummy * (a (.virt 9403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1761 a h), ← (publicBatchWrapper86_f1762 a h), (publicBatchWrapper86_f1763 a h), kzero]


theorem feeAt_47 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 47).isDummy * ((row a 47).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 47) = bnot (row a 47).isDummy := by rw [(publicBatchWrapper86_f469 a h), dummyWireEq_47 a h]
  show bnot (row a 47).isDummy * (a (.virt 9404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1764 a h), ← (publicBatchWrapper86_f1765 a h), (publicBatchWrapper86_f1766 a h), kzero]


theorem blockAt_47 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 47).isDummy * ((row a 47).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 47) = bnot (row a 47).isDummy := by rw [(publicBatchWrapper86_f469 a h), dummyWireEq_47 a h]
  intro j; fin_cases j
  · show bnot (row a 47).isDummy * (a (.virt 9405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1767 a h), ← (publicBatchWrapper86_f1768 a h), (publicBatchWrapper86_f1769 a h), kzero]
  · show bnot (row a 47).isDummy * (a (.virt 9406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1770 a h), ← (publicBatchWrapper86_f1771 a h), (publicBatchWrapper86_f1772 a h), kzero]
  · show bnot (row a 47).isDummy * (a (.virt 9407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1773 a h), ← (publicBatchWrapper86_f1774 a h), (publicBatchWrapper86_f1775 a h), kzero]
  · show bnot (row a 47).isDummy * (a (.virt 9408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1776 a h), ← (publicBatchWrapper86_f1777 a h), (publicBatchWrapper86_f1778 a h), kzero]


theorem numberAt_47 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 47).isDummy * ((row a 47).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 48 47) = bnot (row a 47).isDummy := by rw [(publicBatchWrapper86_f469 a h), dummyWireEq_47 a h]
  show bnot (row a 47).isDummy * (a (.virt 9409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1779 a h), ← (publicBatchWrapper86_f1780 a h), (publicBatchWrapper86_f1781 a h), kzero]


theorem countAt_47 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 47).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 9402)).val = 32
  rw [(publicBatchWrapper86_f47 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_48 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 49 59) = (row a 48).isDummy := by
  rw [(publicBatchWrapper86_f476 a h), (publicBatchWrapper86_f474 a h), (publicBatchWrapper86_f475 a h)]; rfl


theorem dummyAt_48 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 48) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f470 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f471 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f472 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f473 a h); rw [kzero] at e; exact e


theorem assetAt_48 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 48).isDummy * ((row a 48).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 3) = bnot (row a 48).isDummy := by rw [(publicBatchWrapper86_f477 a h), dummyWireEq_48 a h]
  show bnot (row a 48).isDummy * (a (.virt 9603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1782 a h), ← (publicBatchWrapper86_f1783 a h), (publicBatchWrapper86_f1784 a h), kzero]


theorem feeAt_48 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 48).isDummy * ((row a 48).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 3) = bnot (row a 48).isDummy := by rw [(publicBatchWrapper86_f477 a h), dummyWireEq_48 a h]
  show bnot (row a 48).isDummy * (a (.virt 9604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1785 a h), ← (publicBatchWrapper86_f1786 a h), (publicBatchWrapper86_f1787 a h), kzero]


theorem blockAt_48 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 48).isDummy * ((row a 48).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 3) = bnot (row a 48).isDummy := by rw [(publicBatchWrapper86_f477 a h), dummyWireEq_48 a h]
  intro j; fin_cases j
  · show bnot (row a 48).isDummy * (a (.virt 9605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1788 a h), ← (publicBatchWrapper86_f1789 a h), (publicBatchWrapper86_f1790 a h), kzero]
  · show bnot (row a 48).isDummy * (a (.virt 9606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1791 a h), ← (publicBatchWrapper86_f1792 a h), (publicBatchWrapper86_f1793 a h), kzero]
  · show bnot (row a 48).isDummy * (a (.virt 9607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1794 a h), ← (publicBatchWrapper86_f1795 a h), (publicBatchWrapper86_f1796 a h), kzero]
  · show bnot (row a 48).isDummy * (a (.virt 9608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1797 a h), ← (publicBatchWrapper86_f1798 a h), (publicBatchWrapper86_f1799 a h), kzero]


theorem numberAt_48 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 48).isDummy * ((row a 48).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 3) = bnot (row a 48).isDummy := by rw [(publicBatchWrapper86_f477 a h), dummyWireEq_48 a h]
  show bnot (row a 48).isDummy * (a (.virt 9609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1800 a h), ← (publicBatchWrapper86_f1801 a h), (publicBatchWrapper86_f1802 a h), kzero]


theorem countAt_48 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 48).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 9602)).val = 32
  rw [(publicBatchWrapper86_f48 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_49 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 51 23) = (row a 49).isDummy := by
  rw [(publicBatchWrapper86_f484 a h), (publicBatchWrapper86_f482 a h), (publicBatchWrapper86_f483 a h)]; rfl


theorem dummyAt_49 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 49) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f478 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f479 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f480 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f481 a h); rw [kzero] at e; exact e


theorem assetAt_49 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 49).isDummy * ((row a 49).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 39) = bnot (row a 49).isDummy := by rw [(publicBatchWrapper86_f485 a h), dummyWireEq_49 a h]
  show bnot (row a 49).isDummy * (a (.virt 9803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1803 a h), ← (publicBatchWrapper86_f1804 a h), (publicBatchWrapper86_f1805 a h), kzero]


theorem feeAt_49 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 49).isDummy * ((row a 49).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 39) = bnot (row a 49).isDummy := by rw [(publicBatchWrapper86_f485 a h), dummyWireEq_49 a h]
  show bnot (row a 49).isDummy * (a (.virt 9804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1806 a h), ← (publicBatchWrapper86_f1807 a h), (publicBatchWrapper86_f1808 a h), kzero]


theorem blockAt_49 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 49).isDummy * ((row a 49).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 39) = bnot (row a 49).isDummy := by rw [(publicBatchWrapper86_f485 a h), dummyWireEq_49 a h]
  intro j; fin_cases j
  · show bnot (row a 49).isDummy * (a (.virt 9805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1809 a h), ← (publicBatchWrapper86_f1810 a h), (publicBatchWrapper86_f1811 a h), kzero]
  · show bnot (row a 49).isDummy * (a (.virt 9806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1812 a h), ← (publicBatchWrapper86_f1813 a h), (publicBatchWrapper86_f1814 a h), kzero]
  · show bnot (row a 49).isDummy * (a (.virt 9807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1815 a h), ← (publicBatchWrapper86_f1816 a h), (publicBatchWrapper86_f1817 a h), kzero]
  · show bnot (row a 49).isDummy * (a (.virt 9808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1818 a h), ← (publicBatchWrapper86_f1819 a h), (publicBatchWrapper86_f1820 a h), kzero]


theorem numberAt_49 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 49).isDummy * ((row a 49).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 39) = bnot (row a 49).isDummy := by rw [(publicBatchWrapper86_f485 a h), dummyWireEq_49 a h]
  show bnot (row a 49).isDummy * (a (.virt 9809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1821 a h), ← (publicBatchWrapper86_f1822 a h), (publicBatchWrapper86_f1823 a h), kzero]


theorem countAt_49 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 49).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 9802)).val = 32
  rw [(publicBatchWrapper86_f49 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_50 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 51 67) = (row a 50).isDummy := by
  rw [(publicBatchWrapper86_f492 a h), (publicBatchWrapper86_f490 a h), (publicBatchWrapper86_f491 a h)]; rfl


theorem dummyAt_50 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 50) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f486 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f487 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f488 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f489 a h); rw [kzero] at e; exact e


theorem assetAt_50 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 50).isDummy * ((row a 50).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 75) = bnot (row a 50).isDummy := by rw [(publicBatchWrapper86_f493 a h), dummyWireEq_50 a h]
  show bnot (row a 50).isDummy * (a (.virt 10003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1824 a h), ← (publicBatchWrapper86_f1825 a h), (publicBatchWrapper86_f1826 a h), kzero]


theorem feeAt_50 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 50).isDummy * ((row a 50).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 75) = bnot (row a 50).isDummy := by rw [(publicBatchWrapper86_f493 a h), dummyWireEq_50 a h]
  show bnot (row a 50).isDummy * (a (.virt 10004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1827 a h), ← (publicBatchWrapper86_f1828 a h), (publicBatchWrapper86_f1829 a h), kzero]


theorem blockAt_50 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 50).isDummy * ((row a 50).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 75) = bnot (row a 50).isDummy := by rw [(publicBatchWrapper86_f493 a h), dummyWireEq_50 a h]
  intro j; fin_cases j
  · show bnot (row a 50).isDummy * (a (.virt 10005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1830 a h), ← (publicBatchWrapper86_f1831 a h), (publicBatchWrapper86_f1832 a h), kzero]
  · show bnot (row a 50).isDummy * (a (.virt 10006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1833 a h), ← (publicBatchWrapper86_f1834 a h), (publicBatchWrapper86_f1835 a h), kzero]
  · show bnot (row a 50).isDummy * (a (.virt 10007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1836 a h), ← (publicBatchWrapper86_f1837 a h), (publicBatchWrapper86_f1838 a h), kzero]
  · show bnot (row a 50).isDummy * (a (.virt 10008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1839 a h), ← (publicBatchWrapper86_f1840 a h), (publicBatchWrapper86_f1841 a h), kzero]


theorem numberAt_50 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 50).isDummy * ((row a 50).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 50 75) = bnot (row a 50).isDummy := by rw [(publicBatchWrapper86_f493 a h), dummyWireEq_50 a h]
  show bnot (row a 50).isDummy * (a (.virt 10009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1842 a h), ← (publicBatchWrapper86_f1843 a h), (publicBatchWrapper86_f1844 a h), kzero]


theorem countAt_50 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 50).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 10002)).val = 32
  rw [(publicBatchWrapper86_f50 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_51 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 53 31) = (row a 51).isDummy := by
  rw [(publicBatchWrapper86_f500 a h), (publicBatchWrapper86_f498 a h), (publicBatchWrapper86_f499 a h)]; rfl


theorem dummyAt_51 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 51) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f494 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f495 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f496 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f497 a h); rw [kzero] at e; exact e


theorem assetAt_51 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 51).isDummy * ((row a 51).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 31) = bnot (row a 51).isDummy := by rw [(publicBatchWrapper86_f501 a h), dummyWireEq_51 a h]
  show bnot (row a 51).isDummy * (a (.virt 10203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1845 a h), ← (publicBatchWrapper86_f1846 a h), (publicBatchWrapper86_f1847 a h), kzero]


theorem feeAt_51 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 51).isDummy * ((row a 51).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 31) = bnot (row a 51).isDummy := by rw [(publicBatchWrapper86_f501 a h), dummyWireEq_51 a h]
  show bnot (row a 51).isDummy * (a (.virt 10204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1848 a h), ← (publicBatchWrapper86_f1849 a h), (publicBatchWrapper86_f1850 a h), kzero]


theorem blockAt_51 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 51).isDummy * ((row a 51).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 31) = bnot (row a 51).isDummy := by rw [(publicBatchWrapper86_f501 a h), dummyWireEq_51 a h]
  intro j; fin_cases j
  · show bnot (row a 51).isDummy * (a (.virt 10205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1851 a h), ← (publicBatchWrapper86_f1852 a h), (publicBatchWrapper86_f1853 a h), kzero]
  · show bnot (row a 51).isDummy * (a (.virt 10206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1854 a h), ← (publicBatchWrapper86_f1855 a h), (publicBatchWrapper86_f1856 a h), kzero]
  · show bnot (row a 51).isDummy * (a (.virt 10207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1857 a h), ← (publicBatchWrapper86_f1858 a h), (publicBatchWrapper86_f1859 a h), kzero]
  · show bnot (row a 51).isDummy * (a (.virt 10208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1860 a h), ← (publicBatchWrapper86_f1861 a h), (publicBatchWrapper86_f1862 a h), kzero]


theorem numberAt_51 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 51).isDummy * ((row a 51).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 31) = bnot (row a 51).isDummy := by rw [(publicBatchWrapper86_f501 a h), dummyWireEq_51 a h]
  show bnot (row a 51).isDummy * (a (.virt 10209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1863 a h), ← (publicBatchWrapper86_f1864 a h), (publicBatchWrapper86_f1865 a h), kzero]


theorem countAt_51 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 51).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 10202)).val = 32
  rw [(publicBatchWrapper86_f51 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_52 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 53 75) = (row a 52).isDummy := by
  rw [(publicBatchWrapper86_f508 a h), (publicBatchWrapper86_f506 a h), (publicBatchWrapper86_f507 a h)]; rfl


theorem dummyAt_52 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 52) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f502 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f503 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f504 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f505 a h); rw [kzero] at e; exact e


theorem assetAt_52 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 52).isDummy * ((row a 52).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 67) = bnot (row a 52).isDummy := by rw [(publicBatchWrapper86_f509 a h), dummyWireEq_52 a h]
  show bnot (row a 52).isDummy * (a (.virt 10403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1866 a h), ← (publicBatchWrapper86_f1867 a h), (publicBatchWrapper86_f1868 a h), kzero]


theorem feeAt_52 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 52).isDummy * ((row a 52).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 67) = bnot (row a 52).isDummy := by rw [(publicBatchWrapper86_f509 a h), dummyWireEq_52 a h]
  show bnot (row a 52).isDummy * (a (.virt 10404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1869 a h), ← (publicBatchWrapper86_f1870 a h), (publicBatchWrapper86_f1871 a h), kzero]


theorem blockAt_52 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 52).isDummy * ((row a 52).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 67) = bnot (row a 52).isDummy := by rw [(publicBatchWrapper86_f509 a h), dummyWireEq_52 a h]
  intro j; fin_cases j
  · show bnot (row a 52).isDummy * (a (.virt 10405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1872 a h), ← (publicBatchWrapper86_f1873 a h), (publicBatchWrapper86_f1874 a h), kzero]
  · show bnot (row a 52).isDummy * (a (.virt 10406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1875 a h), ← (publicBatchWrapper86_f1876 a h), (publicBatchWrapper86_f1877 a h), kzero]
  · show bnot (row a 52).isDummy * (a (.virt 10407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1878 a h), ← (publicBatchWrapper86_f1879 a h), (publicBatchWrapper86_f1880 a h), kzero]
  · show bnot (row a 52).isDummy * (a (.virt 10408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1881 a h), ← (publicBatchWrapper86_f1882 a h), (publicBatchWrapper86_f1883 a h), kzero]


theorem numberAt_52 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 52).isDummy * ((row a 52).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 52 67) = bnot (row a 52).isDummy := by rw [(publicBatchWrapper86_f509 a h), dummyWireEq_52 a h]
  show bnot (row a 52).isDummy * (a (.virt 10409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1884 a h), ← (publicBatchWrapper86_f1885 a h), (publicBatchWrapper86_f1886 a h), kzero]


theorem countAt_52 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 52).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 10402)).val = 32
  rw [(publicBatchWrapper86_f52 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_53 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 54 39) = (row a 53).isDummy := by
  rw [(publicBatchWrapper86_f516 a h), (publicBatchWrapper86_f514 a h), (publicBatchWrapper86_f515 a h)]; rfl


theorem dummyAt_53 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 53) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f510 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f511 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f512 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f513 a h); rw [kzero] at e; exact e


theorem assetAt_53 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 53).isDummy * ((row a 53).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 23) = bnot (row a 53).isDummy := by rw [(publicBatchWrapper86_f517 a h), dummyWireEq_53 a h]
  show bnot (row a 53).isDummy * (a (.virt 10603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1887 a h), ← (publicBatchWrapper86_f1888 a h), (publicBatchWrapper86_f1889 a h), kzero]


theorem feeAt_53 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 53).isDummy * ((row a 53).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 23) = bnot (row a 53).isDummy := by rw [(publicBatchWrapper86_f517 a h), dummyWireEq_53 a h]
  show bnot (row a 53).isDummy * (a (.virt 10604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1890 a h), ← (publicBatchWrapper86_f1891 a h), (publicBatchWrapper86_f1892 a h), kzero]


theorem blockAt_53 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 53).isDummy * ((row a 53).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 23) = bnot (row a 53).isDummy := by rw [(publicBatchWrapper86_f517 a h), dummyWireEq_53 a h]
  intro j; fin_cases j
  · show bnot (row a 53).isDummy * (a (.virt 10605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1893 a h), ← (publicBatchWrapper86_f1894 a h), (publicBatchWrapper86_f1895 a h), kzero]
  · show bnot (row a 53).isDummy * (a (.virt 10606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1896 a h), ← (publicBatchWrapper86_f1897 a h), (publicBatchWrapper86_f1898 a h), kzero]
  · show bnot (row a 53).isDummy * (a (.virt 10607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1899 a h), ← (publicBatchWrapper86_f1900 a h), (publicBatchWrapper86_f1901 a h), kzero]
  · show bnot (row a 53).isDummy * (a (.virt 10608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1902 a h), ← (publicBatchWrapper86_f1903 a h), (publicBatchWrapper86_f1904 a h), kzero]


theorem numberAt_53 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 53).isDummy * ((row a 53).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 23) = bnot (row a 53).isDummy := by rw [(publicBatchWrapper86_f517 a h), dummyWireEq_53 a h]
  show bnot (row a 53).isDummy * (a (.virt 10609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1905 a h), ← (publicBatchWrapper86_f1906 a h), (publicBatchWrapper86_f1907 a h), kzero]


theorem countAt_53 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 53).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 10602)).val = 32
  rw [(publicBatchWrapper86_f53 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_54 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 56 3) = (row a 54).isDummy := by
  rw [(publicBatchWrapper86_f524 a h), (publicBatchWrapper86_f522 a h), (publicBatchWrapper86_f523 a h)]; rfl


theorem dummyAt_54 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 54) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f518 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f519 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f520 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f521 a h); rw [kzero] at e; exact e


theorem assetAt_54 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 54).isDummy * ((row a 54).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 59) = bnot (row a 54).isDummy := by rw [(publicBatchWrapper86_f525 a h), dummyWireEq_54 a h]
  show bnot (row a 54).isDummy * (a (.virt 10803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1908 a h), ← (publicBatchWrapper86_f1909 a h), (publicBatchWrapper86_f1910 a h), kzero]


theorem feeAt_54 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 54).isDummy * ((row a 54).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 59) = bnot (row a 54).isDummy := by rw [(publicBatchWrapper86_f525 a h), dummyWireEq_54 a h]
  show bnot (row a 54).isDummy * (a (.virt 10804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1911 a h), ← (publicBatchWrapper86_f1912 a h), (publicBatchWrapper86_f1913 a h), kzero]


theorem blockAt_54 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 54).isDummy * ((row a 54).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 59) = bnot (row a 54).isDummy := by rw [(publicBatchWrapper86_f525 a h), dummyWireEq_54 a h]
  intro j; fin_cases j
  · show bnot (row a 54).isDummy * (a (.virt 10805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1914 a h), ← (publicBatchWrapper86_f1915 a h), (publicBatchWrapper86_f1916 a h), kzero]
  · show bnot (row a 54).isDummy * (a (.virt 10806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1917 a h), ← (publicBatchWrapper86_f1918 a h), (publicBatchWrapper86_f1919 a h), kzero]
  · show bnot (row a 54).isDummy * (a (.virt 10807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1920 a h), ← (publicBatchWrapper86_f1921 a h), (publicBatchWrapper86_f1922 a h), kzero]
  · show bnot (row a 54).isDummy * (a (.virt 10808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1923 a h), ← (publicBatchWrapper86_f1924 a h), (publicBatchWrapper86_f1925 a h), kzero]


theorem numberAt_54 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 54).isDummy * ((row a 54).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 55 59) = bnot (row a 54).isDummy := by rw [(publicBatchWrapper86_f525 a h), dummyWireEq_54 a h]
  show bnot (row a 54).isDummy * (a (.virt 10809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1926 a h), ← (publicBatchWrapper86_f1927 a h), (publicBatchWrapper86_f1928 a h), kzero]


theorem countAt_54 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 54).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 10802)).val = 32
  rw [(publicBatchWrapper86_f54 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_55 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 56 47) = (row a 55).isDummy := by
  rw [(publicBatchWrapper86_f532 a h), (publicBatchWrapper86_f530 a h), (publicBatchWrapper86_f531 a h)]; rfl


theorem dummyAt_55 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 55) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f526 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f527 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f528 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f529 a h); rw [kzero] at e; exact e


theorem assetAt_55 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 55).isDummy * ((row a 55).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 15) = bnot (row a 55).isDummy := by rw [(publicBatchWrapper86_f533 a h), dummyWireEq_55 a h]
  show bnot (row a 55).isDummy * (a (.virt 11003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1929 a h), ← (publicBatchWrapper86_f1930 a h), (publicBatchWrapper86_f1931 a h), kzero]


theorem feeAt_55 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 55).isDummy * ((row a 55).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 15) = bnot (row a 55).isDummy := by rw [(publicBatchWrapper86_f533 a h), dummyWireEq_55 a h]
  show bnot (row a 55).isDummy * (a (.virt 11004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1932 a h), ← (publicBatchWrapper86_f1933 a h), (publicBatchWrapper86_f1934 a h), kzero]


theorem blockAt_55 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 55).isDummy * ((row a 55).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 15) = bnot (row a 55).isDummy := by rw [(publicBatchWrapper86_f533 a h), dummyWireEq_55 a h]
  intro j; fin_cases j
  · show bnot (row a 55).isDummy * (a (.virt 11005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1935 a h), ← (publicBatchWrapper86_f1936 a h), (publicBatchWrapper86_f1937 a h), kzero]
  · show bnot (row a 55).isDummy * (a (.virt 11006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1938 a h), ← (publicBatchWrapper86_f1939 a h), (publicBatchWrapper86_f1940 a h), kzero]
  · show bnot (row a 55).isDummy * (a (.virt 11007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1941 a h), ← (publicBatchWrapper86_f1942 a h), (publicBatchWrapper86_f1943 a h), kzero]
  · show bnot (row a 55).isDummy * (a (.virt 11008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1944 a h), ← (publicBatchWrapper86_f1945 a h), (publicBatchWrapper86_f1946 a h), kzero]


theorem numberAt_55 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 55).isDummy * ((row a 55).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 15) = bnot (row a 55).isDummy := by rw [(publicBatchWrapper86_f533 a h), dummyWireEq_55 a h]
  show bnot (row a 55).isDummy * (a (.virt 11009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1947 a h), ← (publicBatchWrapper86_f1948 a h), (publicBatchWrapper86_f1949 a h), kzero]


theorem countAt_55 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 55).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 11002)).val = 32
  rw [(publicBatchWrapper86_f55 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_56 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 58 11) = (row a 56).isDummy := by
  rw [(publicBatchWrapper86_f540 a h), (publicBatchWrapper86_f538 a h), (publicBatchWrapper86_f539 a h)]; rfl


theorem dummyAt_56 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 56) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f534 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f535 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f536 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f537 a h); rw [kzero] at e; exact e


theorem assetAt_56 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 56).isDummy * ((row a 56).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 51) = bnot (row a 56).isDummy := by rw [(publicBatchWrapper86_f541 a h), dummyWireEq_56 a h]
  show bnot (row a 56).isDummy * (a (.virt 11203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1950 a h), ← (publicBatchWrapper86_f1951 a h), (publicBatchWrapper86_f1952 a h), kzero]


theorem feeAt_56 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 56).isDummy * ((row a 56).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 51) = bnot (row a 56).isDummy := by rw [(publicBatchWrapper86_f541 a h), dummyWireEq_56 a h]
  show bnot (row a 56).isDummy * (a (.virt 11204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1953 a h), ← (publicBatchWrapper86_f1954 a h), (publicBatchWrapper86_f1955 a h), kzero]


theorem blockAt_56 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 56).isDummy * ((row a 56).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 51) = bnot (row a 56).isDummy := by rw [(publicBatchWrapper86_f541 a h), dummyWireEq_56 a h]
  intro j; fin_cases j
  · show bnot (row a 56).isDummy * (a (.virt 11205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1956 a h), ← (publicBatchWrapper86_f1957 a h), (publicBatchWrapper86_f1958 a h), kzero]
  · show bnot (row a 56).isDummy * (a (.virt 11206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1959 a h), ← (publicBatchWrapper86_f1960 a h), (publicBatchWrapper86_f1961 a h), kzero]
  · show bnot (row a 56).isDummy * (a (.virt 11207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1962 a h), ← (publicBatchWrapper86_f1963 a h), (publicBatchWrapper86_f1964 a h), kzero]
  · show bnot (row a 56).isDummy * (a (.virt 11208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1965 a h), ← (publicBatchWrapper86_f1966 a h), (publicBatchWrapper86_f1967 a h), kzero]


theorem numberAt_56 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 56).isDummy * ((row a 56).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 57 51) = bnot (row a 56).isDummy := by rw [(publicBatchWrapper86_f541 a h), dummyWireEq_56 a h]
  show bnot (row a 56).isDummy * (a (.virt 11209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1968 a h), ← (publicBatchWrapper86_f1969 a h), (publicBatchWrapper86_f1970 a h), kzero]


theorem countAt_56 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 56).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 11202)).val = 32
  rw [(publicBatchWrapper86_f56 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_57 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 58 55) = (row a 57).isDummy := by
  rw [(publicBatchWrapper86_f548 a h), (publicBatchWrapper86_f546 a h), (publicBatchWrapper86_f547 a h)]; rfl


theorem dummyAt_57 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 57) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f542 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f543 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f544 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f545 a h); rw [kzero] at e; exact e


theorem assetAt_57 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 57).isDummy * ((row a 57).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 7) = bnot (row a 57).isDummy := by rw [(publicBatchWrapper86_f549 a h), dummyWireEq_57 a h]
  show bnot (row a 57).isDummy * (a (.virt 11403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1971 a h), ← (publicBatchWrapper86_f1972 a h), (publicBatchWrapper86_f1973 a h), kzero]


theorem feeAt_57 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 57).isDummy * ((row a 57).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 7) = bnot (row a 57).isDummy := by rw [(publicBatchWrapper86_f549 a h), dummyWireEq_57 a h]
  show bnot (row a 57).isDummy * (a (.virt 11404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1974 a h), ← (publicBatchWrapper86_f1975 a h), (publicBatchWrapper86_f1976 a h), kzero]


theorem blockAt_57 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 57).isDummy * ((row a 57).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 7) = bnot (row a 57).isDummy := by rw [(publicBatchWrapper86_f549 a h), dummyWireEq_57 a h]
  intro j; fin_cases j
  · show bnot (row a 57).isDummy * (a (.virt 11405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1977 a h), ← (publicBatchWrapper86_f1978 a h), (publicBatchWrapper86_f1979 a h), kzero]
  · show bnot (row a 57).isDummy * (a (.virt 11406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1980 a h), ← (publicBatchWrapper86_f1981 a h), (publicBatchWrapper86_f1982 a h), kzero]
  · show bnot (row a 57).isDummy * (a (.virt 11407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1983 a h), ← (publicBatchWrapper86_f1984 a h), (publicBatchWrapper86_f1985 a h), kzero]
  · show bnot (row a 57).isDummy * (a (.virt 11408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1986 a h), ← (publicBatchWrapper86_f1987 a h), (publicBatchWrapper86_f1988 a h), kzero]


theorem numberAt_57 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 57).isDummy * ((row a 57).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 7) = bnot (row a 57).isDummy := by rw [(publicBatchWrapper86_f549 a h), dummyWireEq_57 a h]
  show bnot (row a 57).isDummy * (a (.virt 11409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1989 a h), ← (publicBatchWrapper86_f1990 a h), (publicBatchWrapper86_f1991 a h), kzero]


theorem countAt_57 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 57).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 11402)).val = 32
  rw [(publicBatchWrapper86_f57 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_58 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 60 19) = (row a 58).isDummy := by
  rw [(publicBatchWrapper86_f556 a h), (publicBatchWrapper86_f554 a h), (publicBatchWrapper86_f555 a h)]; rfl


theorem dummyAt_58 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 58) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f550 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f551 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f552 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f553 a h); rw [kzero] at e; exact e


theorem assetAt_58 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 58).isDummy * ((row a 58).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 43) = bnot (row a 58).isDummy := by rw [(publicBatchWrapper86_f557 a h), dummyWireEq_58 a h]
  show bnot (row a 58).isDummy * (a (.virt 11603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1992 a h), ← (publicBatchWrapper86_f1993 a h), (publicBatchWrapper86_f1994 a h), kzero]


theorem feeAt_58 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 58).isDummy * ((row a 58).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 43) = bnot (row a 58).isDummy := by rw [(publicBatchWrapper86_f557 a h), dummyWireEq_58 a h]
  show bnot (row a 58).isDummy * (a (.virt 11604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f1995 a h), ← (publicBatchWrapper86_f1996 a h), (publicBatchWrapper86_f1997 a h), kzero]


theorem blockAt_58 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 58).isDummy * ((row a 58).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 43) = bnot (row a 58).isDummy := by rw [(publicBatchWrapper86_f557 a h), dummyWireEq_58 a h]
  intro j; fin_cases j
  · show bnot (row a 58).isDummy * (a (.virt 11605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f1998 a h), ← (publicBatchWrapper86_f1999 a h), (publicBatchWrapper86_f2000 a h), kzero]
  · show bnot (row a 58).isDummy * (a (.virt 11606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2001 a h), ← (publicBatchWrapper86_f2002 a h), (publicBatchWrapper86_f2003 a h), kzero]
  · show bnot (row a 58).isDummy * (a (.virt 11607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2004 a h), ← (publicBatchWrapper86_f2005 a h), (publicBatchWrapper86_f2006 a h), kzero]
  · show bnot (row a 58).isDummy * (a (.virt 11608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2007 a h), ← (publicBatchWrapper86_f2008 a h), (publicBatchWrapper86_f2009 a h), kzero]


theorem numberAt_58 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 58).isDummy * ((row a 58).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 43) = bnot (row a 58).isDummy := by rw [(publicBatchWrapper86_f557 a h), dummyWireEq_58 a h]
  show bnot (row a 58).isDummy * (a (.virt 11609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2010 a h), ← (publicBatchWrapper86_f2011 a h), (publicBatchWrapper86_f2012 a h), kzero]


theorem countAt_58 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 58).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 11602)).val = 32
  rw [(publicBatchWrapper86_f58 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_59 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 60 63) = (row a 59).isDummy := by
  rw [(publicBatchWrapper86_f564 a h), (publicBatchWrapper86_f562 a h), (publicBatchWrapper86_f563 a h)]; rfl


theorem dummyAt_59 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 59) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f558 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f559 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f560 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f561 a h); rw [kzero] at e; exact e


theorem assetAt_59 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 59).isDummy * ((row a 59).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 79) = bnot (row a 59).isDummy := by rw [(publicBatchWrapper86_f565 a h), dummyWireEq_59 a h]
  show bnot (row a 59).isDummy * (a (.virt 11803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2013 a h), ← (publicBatchWrapper86_f2014 a h), (publicBatchWrapper86_f2015 a h), kzero]


theorem feeAt_59 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 59).isDummy * ((row a 59).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 79) = bnot (row a 59).isDummy := by rw [(publicBatchWrapper86_f565 a h), dummyWireEq_59 a h]
  show bnot (row a 59).isDummy * (a (.virt 11804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2016 a h), ← (publicBatchWrapper86_f2017 a h), (publicBatchWrapper86_f2018 a h), kzero]


theorem blockAt_59 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 59).isDummy * ((row a 59).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 79) = bnot (row a 59).isDummy := by rw [(publicBatchWrapper86_f565 a h), dummyWireEq_59 a h]
  intro j; fin_cases j
  · show bnot (row a 59).isDummy * (a (.virt 11805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2019 a h), ← (publicBatchWrapper86_f2020 a h), (publicBatchWrapper86_f2021 a h), kzero]
  · show bnot (row a 59).isDummy * (a (.virt 11806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2022 a h), ← (publicBatchWrapper86_f2023 a h), (publicBatchWrapper86_f2024 a h), kzero]
  · show bnot (row a 59).isDummy * (a (.virt 11807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2025 a h), ← (publicBatchWrapper86_f2026 a h), (publicBatchWrapper86_f2027 a h), kzero]
  · show bnot (row a 59).isDummy * (a (.virt 11808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2028 a h), ← (publicBatchWrapper86_f2029 a h), (publicBatchWrapper86_f2030 a h), kzero]


theorem numberAt_59 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 59).isDummy * ((row a 59).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 59 79) = bnot (row a 59).isDummy := by rw [(publicBatchWrapper86_f565 a h), dummyWireEq_59 a h]
  show bnot (row a 59).isDummy * (a (.virt 11809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2031 a h), ← (publicBatchWrapper86_f2032 a h), (publicBatchWrapper86_f2033 a h), kzero]


theorem countAt_59 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 59).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 11802)).val = 32
  rw [(publicBatchWrapper86_f59 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_60 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 62 27) = (row a 60).isDummy := by
  rw [(publicBatchWrapper86_f572 a h), (publicBatchWrapper86_f570 a h), (publicBatchWrapper86_f571 a h)]; rfl


theorem dummyAt_60 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 60) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f566 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f567 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f568 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f569 a h); rw [kzero] at e; exact e


theorem assetAt_60 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 60).isDummy * ((row a 60).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 35) = bnot (row a 60).isDummy := by rw [(publicBatchWrapper86_f573 a h), dummyWireEq_60 a h]
  show bnot (row a 60).isDummy * (a (.virt 12003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2034 a h), ← (publicBatchWrapper86_f2035 a h), (publicBatchWrapper86_f2036 a h), kzero]


theorem feeAt_60 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 60).isDummy * ((row a 60).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 35) = bnot (row a 60).isDummy := by rw [(publicBatchWrapper86_f573 a h), dummyWireEq_60 a h]
  show bnot (row a 60).isDummy * (a (.virt 12004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2037 a h), ← (publicBatchWrapper86_f2038 a h), (publicBatchWrapper86_f2039 a h), kzero]


theorem blockAt_60 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 60).isDummy * ((row a 60).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 35) = bnot (row a 60).isDummy := by rw [(publicBatchWrapper86_f573 a h), dummyWireEq_60 a h]
  intro j; fin_cases j
  · show bnot (row a 60).isDummy * (a (.virt 12005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2040 a h), ← (publicBatchWrapper86_f2041 a h), (publicBatchWrapper86_f2042 a h), kzero]
  · show bnot (row a 60).isDummy * (a (.virt 12006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2043 a h), ← (publicBatchWrapper86_f2044 a h), (publicBatchWrapper86_f2045 a h), kzero]
  · show bnot (row a 60).isDummy * (a (.virt 12007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2046 a h), ← (publicBatchWrapper86_f2047 a h), (publicBatchWrapper86_f2048 a h), kzero]
  · show bnot (row a 60).isDummy * (a (.virt 12008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2049 a h), ← (publicBatchWrapper86_f2050 a h), (publicBatchWrapper86_f2051 a h), kzero]


theorem numberAt_60 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 60).isDummy * ((row a 60).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 35) = bnot (row a 60).isDummy := by rw [(publicBatchWrapper86_f573 a h), dummyWireEq_60 a h]
  show bnot (row a 60).isDummy * (a (.virt 12009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2052 a h), ← (publicBatchWrapper86_f2053 a h), (publicBatchWrapper86_f2054 a h), kzero]


theorem countAt_60 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 60).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 12002)).val = 32
  rw [(publicBatchWrapper86_f60 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_61 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 62 71) = (row a 61).isDummy := by
  rw [(publicBatchWrapper86_f580 a h), (publicBatchWrapper86_f578 a h), (publicBatchWrapper86_f579 a h)]; rfl


theorem dummyAt_61 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 61) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f574 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f575 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f576 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f577 a h); rw [kzero] at e; exact e


theorem assetAt_61 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 61).isDummy * ((row a 61).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 71) = bnot (row a 61).isDummy := by rw [(publicBatchWrapper86_f581 a h), dummyWireEq_61 a h]
  show bnot (row a 61).isDummy * (a (.virt 12203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2055 a h), ← (publicBatchWrapper86_f2056 a h), (publicBatchWrapper86_f2057 a h), kzero]


theorem feeAt_61 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 61).isDummy * ((row a 61).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 71) = bnot (row a 61).isDummy := by rw [(publicBatchWrapper86_f581 a h), dummyWireEq_61 a h]
  show bnot (row a 61).isDummy * (a (.virt 12204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2058 a h), ← (publicBatchWrapper86_f2059 a h), (publicBatchWrapper86_f2060 a h), kzero]


theorem blockAt_61 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 61).isDummy * ((row a 61).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 71) = bnot (row a 61).isDummy := by rw [(publicBatchWrapper86_f581 a h), dummyWireEq_61 a h]
  intro j; fin_cases j
  · show bnot (row a 61).isDummy * (a (.virt 12205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2061 a h), ← (publicBatchWrapper86_f2062 a h), (publicBatchWrapper86_f2063 a h), kzero]
  · show bnot (row a 61).isDummy * (a (.virt 12206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2064 a h), ← (publicBatchWrapper86_f2065 a h), (publicBatchWrapper86_f2066 a h), kzero]
  · show bnot (row a 61).isDummy * (a (.virt 12207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2067 a h), ← (publicBatchWrapper86_f2068 a h), (publicBatchWrapper86_f2069 a h), kzero]
  · show bnot (row a 61).isDummy * (a (.virt 12208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2070 a h), ← (publicBatchWrapper86_f2071 a h), (publicBatchWrapper86_f2072 a h), kzero]


theorem numberAt_61 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 61).isDummy * ((row a 61).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 61 71) = bnot (row a 61).isDummy := by rw [(publicBatchWrapper86_f581 a h), dummyWireEq_61 a h]
  show bnot (row a 61).isDummy * (a (.virt 12209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2073 a h), ← (publicBatchWrapper86_f2074 a h), (publicBatchWrapper86_f2075 a h), kzero]


theorem countAt_61 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 61).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 12202)).val = 32
  rw [(publicBatchWrapper86_f61 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_62 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 64 35) = (row a 62).isDummy := by
  rw [(publicBatchWrapper86_f588 a h), (publicBatchWrapper86_f586 a h), (publicBatchWrapper86_f587 a h)]; rfl


theorem dummyAt_62 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 62) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f582 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f583 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f584 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f585 a h); rw [kzero] at e; exact e


theorem assetAt_62 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 62).isDummy * ((row a 62).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 27) = bnot (row a 62).isDummy := by rw [(publicBatchWrapper86_f589 a h), dummyWireEq_62 a h]
  show bnot (row a 62).isDummy * (a (.virt 12403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2076 a h), ← (publicBatchWrapper86_f2077 a h), (publicBatchWrapper86_f2078 a h), kzero]


theorem feeAt_62 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 62).isDummy * ((row a 62).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 27) = bnot (row a 62).isDummy := by rw [(publicBatchWrapper86_f589 a h), dummyWireEq_62 a h]
  show bnot (row a 62).isDummy * (a (.virt 12404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2079 a h), ← (publicBatchWrapper86_f2080 a h), (publicBatchWrapper86_f2081 a h), kzero]


theorem blockAt_62 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 62).isDummy * ((row a 62).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 27) = bnot (row a 62).isDummy := by rw [(publicBatchWrapper86_f589 a h), dummyWireEq_62 a h]
  intro j; fin_cases j
  · show bnot (row a 62).isDummy * (a (.virt 12405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2082 a h), ← (publicBatchWrapper86_f2083 a h), (publicBatchWrapper86_f2084 a h), kzero]
  · show bnot (row a 62).isDummy * (a (.virt 12406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2085 a h), ← (publicBatchWrapper86_f2086 a h), (publicBatchWrapper86_f2087 a h), kzero]
  · show bnot (row a 62).isDummy * (a (.virt 12407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2088 a h), ← (publicBatchWrapper86_f2089 a h), (publicBatchWrapper86_f2090 a h), kzero]
  · show bnot (row a 62).isDummy * (a (.virt 12408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2091 a h), ← (publicBatchWrapper86_f2092 a h), (publicBatchWrapper86_f2093 a h), kzero]


theorem numberAt_62 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 62).isDummy * ((row a 62).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 27) = bnot (row a 62).isDummy := by rw [(publicBatchWrapper86_f589 a h), dummyWireEq_62 a h]
  show bnot (row a 62).isDummy * (a (.virt 12409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2094 a h), ← (publicBatchWrapper86_f2095 a h), (publicBatchWrapper86_f2096 a h), kzero]


theorem countAt_62 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 62).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 12402)).val = 32
  rw [(publicBatchWrapper86_f62 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_63 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 64 79) = (row a 63).isDummy := by
  rw [(publicBatchWrapper86_f596 a h), (publicBatchWrapper86_f594 a h), (publicBatchWrapper86_f595 a h)]; rfl


theorem dummyAt_63 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 63) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f590 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f591 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f592 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f593 a h); rw [kzero] at e; exact e


theorem assetAt_63 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 63).isDummy * ((row a 63).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 63) = bnot (row a 63).isDummy := by rw [(publicBatchWrapper86_f597 a h), dummyWireEq_63 a h]
  show bnot (row a 63).isDummy * (a (.virt 12603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2097 a h), ← (publicBatchWrapper86_f2098 a h), (publicBatchWrapper86_f2099 a h), kzero]


theorem feeAt_63 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 63).isDummy * ((row a 63).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 63) = bnot (row a 63).isDummy := by rw [(publicBatchWrapper86_f597 a h), dummyWireEq_63 a h]
  show bnot (row a 63).isDummy * (a (.virt 12604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2100 a h), ← (publicBatchWrapper86_f2101 a h), (publicBatchWrapper86_f2102 a h), kzero]


theorem blockAt_63 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 63).isDummy * ((row a 63).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 63) = bnot (row a 63).isDummy := by rw [(publicBatchWrapper86_f597 a h), dummyWireEq_63 a h]
  intro j; fin_cases j
  · show bnot (row a 63).isDummy * (a (.virt 12605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2103 a h), ← (publicBatchWrapper86_f2104 a h), (publicBatchWrapper86_f2105 a h), kzero]
  · show bnot (row a 63).isDummy * (a (.virt 12606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2106 a h), ← (publicBatchWrapper86_f2107 a h), (publicBatchWrapper86_f2108 a h), kzero]
  · show bnot (row a 63).isDummy * (a (.virt 12607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2109 a h), ← (publicBatchWrapper86_f2110 a h), (publicBatchWrapper86_f2111 a h), kzero]
  · show bnot (row a 63).isDummy * (a (.virt 12608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2112 a h), ← (publicBatchWrapper86_f2113 a h), (publicBatchWrapper86_f2114 a h), kzero]


theorem numberAt_63 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 63).isDummy * ((row a 63).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 63 63) = bnot (row a 63).isDummy := by rw [(publicBatchWrapper86_f597 a h), dummyWireEq_63 a h]
  show bnot (row a 63).isDummy * (a (.virt 12609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2115 a h), ← (publicBatchWrapper86_f2116 a h), (publicBatchWrapper86_f2117 a h), kzero]


theorem countAt_63 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 63).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 12602)).val = 32
  rw [(publicBatchWrapper86_f63 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_64 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 65 43) = (row a 64).isDummy := by
  rw [(publicBatchWrapper86_f604 a h), (publicBatchWrapper86_f602 a h), (publicBatchWrapper86_f603 a h)]; rfl


theorem dummyAt_64 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 64) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f598 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f599 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f600 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f601 a h); rw [kzero] at e; exact e


theorem assetAt_64 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 64).isDummy * ((row a 64).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 19) = bnot (row a 64).isDummy := by rw [(publicBatchWrapper86_f605 a h), dummyWireEq_64 a h]
  show bnot (row a 64).isDummy * (a (.virt 12803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2118 a h), ← (publicBatchWrapper86_f2119 a h), (publicBatchWrapper86_f2120 a h), kzero]


theorem feeAt_64 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 64).isDummy * ((row a 64).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 19) = bnot (row a 64).isDummy := by rw [(publicBatchWrapper86_f605 a h), dummyWireEq_64 a h]
  show bnot (row a 64).isDummy * (a (.virt 12804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2121 a h), ← (publicBatchWrapper86_f2122 a h), (publicBatchWrapper86_f2123 a h), kzero]


theorem blockAt_64 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 64).isDummy * ((row a 64).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 19) = bnot (row a 64).isDummy := by rw [(publicBatchWrapper86_f605 a h), dummyWireEq_64 a h]
  intro j; fin_cases j
  · show bnot (row a 64).isDummy * (a (.virt 12805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2124 a h), ← (publicBatchWrapper86_f2125 a h), (publicBatchWrapper86_f2126 a h), kzero]
  · show bnot (row a 64).isDummy * (a (.virt 12806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2127 a h), ← (publicBatchWrapper86_f2128 a h), (publicBatchWrapper86_f2129 a h), kzero]
  · show bnot (row a 64).isDummy * (a (.virt 12807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2130 a h), ← (publicBatchWrapper86_f2131 a h), (publicBatchWrapper86_f2132 a h), kzero]
  · show bnot (row a 64).isDummy * (a (.virt 12808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2133 a h), ← (publicBatchWrapper86_f2134 a h), (publicBatchWrapper86_f2135 a h), kzero]


theorem numberAt_64 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 64).isDummy * ((row a 64).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 19) = bnot (row a 64).isDummy := by rw [(publicBatchWrapper86_f605 a h), dummyWireEq_64 a h]
  show bnot (row a 64).isDummy * (a (.virt 12809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2136 a h), ← (publicBatchWrapper86_f2137 a h), (publicBatchWrapper86_f2138 a h), kzero]


theorem countAt_64 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 64).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 12802)).val = 32
  rw [(publicBatchWrapper86_f64 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_65 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 67 7) = (row a 65).isDummy := by
  rw [(publicBatchWrapper86_f612 a h), (publicBatchWrapper86_f610 a h), (publicBatchWrapper86_f611 a h)]; rfl


theorem dummyAt_65 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 65) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f606 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f607 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f608 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f609 a h); rw [kzero] at e; exact e


theorem assetAt_65 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 65).isDummy * ((row a 65).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 55) = bnot (row a 65).isDummy := by rw [(publicBatchWrapper86_f613 a h), dummyWireEq_65 a h]
  show bnot (row a 65).isDummy * (a (.virt 13003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2139 a h), ← (publicBatchWrapper86_f2140 a h), (publicBatchWrapper86_f2141 a h), kzero]


theorem feeAt_65 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 65).isDummy * ((row a 65).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 55) = bnot (row a 65).isDummy := by rw [(publicBatchWrapper86_f613 a h), dummyWireEq_65 a h]
  show bnot (row a 65).isDummy * (a (.virt 13004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2142 a h), ← (publicBatchWrapper86_f2143 a h), (publicBatchWrapper86_f2144 a h), kzero]


theorem blockAt_65 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 65).isDummy * ((row a 65).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 55) = bnot (row a 65).isDummy := by rw [(publicBatchWrapper86_f613 a h), dummyWireEq_65 a h]
  intro j; fin_cases j
  · show bnot (row a 65).isDummy * (a (.virt 13005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2145 a h), ← (publicBatchWrapper86_f2146 a h), (publicBatchWrapper86_f2147 a h), kzero]
  · show bnot (row a 65).isDummy * (a (.virt 13006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2148 a h), ← (publicBatchWrapper86_f2149 a h), (publicBatchWrapper86_f2150 a h), kzero]
  · show bnot (row a 65).isDummy * (a (.virt 13007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2151 a h), ← (publicBatchWrapper86_f2152 a h), (publicBatchWrapper86_f2153 a h), kzero]
  · show bnot (row a 65).isDummy * (a (.virt 13008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2154 a h), ← (publicBatchWrapper86_f2155 a h), (publicBatchWrapper86_f2156 a h), kzero]


theorem numberAt_65 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 65).isDummy * ((row a 65).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 66 55) = bnot (row a 65).isDummy := by rw [(publicBatchWrapper86_f613 a h), dummyWireEq_65 a h]
  show bnot (row a 65).isDummy * (a (.virt 13009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2157 a h), ← (publicBatchWrapper86_f2158 a h), (publicBatchWrapper86_f2159 a h), kzero]


theorem countAt_65 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 65).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 13002)).val = 32
  rw [(publicBatchWrapper86_f65 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_66 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 67 51) = (row a 66).isDummy := by
  rw [(publicBatchWrapper86_f620 a h), (publicBatchWrapper86_f618 a h), (publicBatchWrapper86_f619 a h)]; rfl


theorem dummyAt_66 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 66) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f614 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f615 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f616 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f617 a h); rw [kzero] at e; exact e


theorem assetAt_66 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 66).isDummy * ((row a 66).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 11) = bnot (row a 66).isDummy := by rw [(publicBatchWrapper86_f621 a h), dummyWireEq_66 a h]
  show bnot (row a 66).isDummy * (a (.virt 13203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2160 a h), ← (publicBatchWrapper86_f2161 a h), (publicBatchWrapper86_f2162 a h), kzero]


theorem feeAt_66 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 66).isDummy * ((row a 66).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 11) = bnot (row a 66).isDummy := by rw [(publicBatchWrapper86_f621 a h), dummyWireEq_66 a h]
  show bnot (row a 66).isDummy * (a (.virt 13204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2163 a h), ← (publicBatchWrapper86_f2164 a h), (publicBatchWrapper86_f2165 a h), kzero]


theorem blockAt_66 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 66).isDummy * ((row a 66).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 11) = bnot (row a 66).isDummy := by rw [(publicBatchWrapper86_f621 a h), dummyWireEq_66 a h]
  intro j; fin_cases j
  · show bnot (row a 66).isDummy * (a (.virt 13205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2166 a h), ← (publicBatchWrapper86_f2167 a h), (publicBatchWrapper86_f2168 a h), kzero]
  · show bnot (row a 66).isDummy * (a (.virt 13206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2169 a h), ← (publicBatchWrapper86_f2170 a h), (publicBatchWrapper86_f2171 a h), kzero]
  · show bnot (row a 66).isDummy * (a (.virt 13207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2172 a h), ← (publicBatchWrapper86_f2173 a h), (publicBatchWrapper86_f2174 a h), kzero]
  · show bnot (row a 66).isDummy * (a (.virt 13208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2175 a h), ← (publicBatchWrapper86_f2176 a h), (publicBatchWrapper86_f2177 a h), kzero]


theorem numberAt_66 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 66).isDummy * ((row a 66).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 11) = bnot (row a 66).isDummy := by rw [(publicBatchWrapper86_f621 a h), dummyWireEq_66 a h]
  show bnot (row a 66).isDummy * (a (.virt 13209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2178 a h), ← (publicBatchWrapper86_f2179 a h), (publicBatchWrapper86_f2180 a h), kzero]


theorem countAt_66 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 66).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 13202)).val = 32
  rw [(publicBatchWrapper86_f66 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_67 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 69 15) = (row a 67).isDummy := by
  rw [(publicBatchWrapper86_f628 a h), (publicBatchWrapper86_f626 a h), (publicBatchWrapper86_f627 a h)]; rfl


theorem dummyAt_67 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 67) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f622 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f623 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f624 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f625 a h); rw [kzero] at e; exact e


theorem assetAt_67 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 67).isDummy * ((row a 67).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 47) = bnot (row a 67).isDummy := by rw [(publicBatchWrapper86_f629 a h), dummyWireEq_67 a h]
  show bnot (row a 67).isDummy * (a (.virt 13403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2181 a h), ← (publicBatchWrapper86_f2182 a h), (publicBatchWrapper86_f2183 a h), kzero]


theorem feeAt_67 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 67).isDummy * ((row a 67).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 47) = bnot (row a 67).isDummy := by rw [(publicBatchWrapper86_f629 a h), dummyWireEq_67 a h]
  show bnot (row a 67).isDummy * (a (.virt 13404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2184 a h), ← (publicBatchWrapper86_f2185 a h), (publicBatchWrapper86_f2186 a h), kzero]


theorem blockAt_67 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 67).isDummy * ((row a 67).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 47) = bnot (row a 67).isDummy := by rw [(publicBatchWrapper86_f629 a h), dummyWireEq_67 a h]
  intro j; fin_cases j
  · show bnot (row a 67).isDummy * (a (.virt 13405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2187 a h), ← (publicBatchWrapper86_f2188 a h), (publicBatchWrapper86_f2189 a h), kzero]
  · show bnot (row a 67).isDummy * (a (.virt 13406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2190 a h), ← (publicBatchWrapper86_f2191 a h), (publicBatchWrapper86_f2192 a h), kzero]
  · show bnot (row a 67).isDummy * (a (.virt 13407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2193 a h), ← (publicBatchWrapper86_f2194 a h), (publicBatchWrapper86_f2195 a h), kzero]
  · show bnot (row a 67).isDummy * (a (.virt 13408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2196 a h), ← (publicBatchWrapper86_f2197 a h), (publicBatchWrapper86_f2198 a h), kzero]


theorem numberAt_67 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 67).isDummy * ((row a 67).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 68 47) = bnot (row a 67).isDummy := by rw [(publicBatchWrapper86_f629 a h), dummyWireEq_67 a h]
  show bnot (row a 67).isDummy * (a (.virt 13409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2199 a h), ← (publicBatchWrapper86_f2200 a h), (publicBatchWrapper86_f2201 a h), kzero]


theorem countAt_67 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 67).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 13402)).val = 32
  rw [(publicBatchWrapper86_f67 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_68 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 69 59) = (row a 68).isDummy := by
  rw [(publicBatchWrapper86_f636 a h), (publicBatchWrapper86_f634 a h), (publicBatchWrapper86_f635 a h)]; rfl


theorem dummyAt_68 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 68) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f630 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f631 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f632 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f633 a h); rw [kzero] at e; exact e


theorem assetAt_68 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 68).isDummy * ((row a 68).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 3) = bnot (row a 68).isDummy := by rw [(publicBatchWrapper86_f637 a h), dummyWireEq_68 a h]
  show bnot (row a 68).isDummy * (a (.virt 13603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2202 a h), ← (publicBatchWrapper86_f2203 a h), (publicBatchWrapper86_f2204 a h), kzero]


theorem feeAt_68 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 68).isDummy * ((row a 68).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 3) = bnot (row a 68).isDummy := by rw [(publicBatchWrapper86_f637 a h), dummyWireEq_68 a h]
  show bnot (row a 68).isDummy * (a (.virt 13604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2205 a h), ← (publicBatchWrapper86_f2206 a h), (publicBatchWrapper86_f2207 a h), kzero]


theorem blockAt_68 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 68).isDummy * ((row a 68).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 3) = bnot (row a 68).isDummy := by rw [(publicBatchWrapper86_f637 a h), dummyWireEq_68 a h]
  intro j; fin_cases j
  · show bnot (row a 68).isDummy * (a (.virt 13605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2208 a h), ← (publicBatchWrapper86_f2209 a h), (publicBatchWrapper86_f2210 a h), kzero]
  · show bnot (row a 68).isDummy * (a (.virt 13606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2211 a h), ← (publicBatchWrapper86_f2212 a h), (publicBatchWrapper86_f2213 a h), kzero]
  · show bnot (row a 68).isDummy * (a (.virt 13607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2214 a h), ← (publicBatchWrapper86_f2215 a h), (publicBatchWrapper86_f2216 a h), kzero]
  · show bnot (row a 68).isDummy * (a (.virt 13608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2217 a h), ← (publicBatchWrapper86_f2218 a h), (publicBatchWrapper86_f2219 a h), kzero]


theorem numberAt_68 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 68).isDummy * ((row a 68).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 3) = bnot (row a 68).isDummy := by rw [(publicBatchWrapper86_f637 a h), dummyWireEq_68 a h]
  show bnot (row a 68).isDummy * (a (.virt 13609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2220 a h), ← (publicBatchWrapper86_f2221 a h), (publicBatchWrapper86_f2222 a h), kzero]


theorem countAt_68 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 68).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 13602)).val = 32
  rw [(publicBatchWrapper86_f68 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_69 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 71 23) = (row a 69).isDummy := by
  rw [(publicBatchWrapper86_f644 a h), (publicBatchWrapper86_f642 a h), (publicBatchWrapper86_f643 a h)]; rfl


theorem dummyAt_69 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 69) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f638 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f639 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f640 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f641 a h); rw [kzero] at e; exact e


theorem assetAt_69 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 69).isDummy * ((row a 69).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 39) = bnot (row a 69).isDummy := by rw [(publicBatchWrapper86_f645 a h), dummyWireEq_69 a h]
  show bnot (row a 69).isDummy * (a (.virt 13803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2223 a h), ← (publicBatchWrapper86_f2224 a h), (publicBatchWrapper86_f2225 a h), kzero]


theorem feeAt_69 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 69).isDummy * ((row a 69).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 39) = bnot (row a 69).isDummy := by rw [(publicBatchWrapper86_f645 a h), dummyWireEq_69 a h]
  show bnot (row a 69).isDummy * (a (.virt 13804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2226 a h), ← (publicBatchWrapper86_f2227 a h), (publicBatchWrapper86_f2228 a h), kzero]


theorem blockAt_69 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 69).isDummy * ((row a 69).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 39) = bnot (row a 69).isDummy := by rw [(publicBatchWrapper86_f645 a h), dummyWireEq_69 a h]
  intro j; fin_cases j
  · show bnot (row a 69).isDummy * (a (.virt 13805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2229 a h), ← (publicBatchWrapper86_f2230 a h), (publicBatchWrapper86_f2231 a h), kzero]
  · show bnot (row a 69).isDummy * (a (.virt 13806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2232 a h), ← (publicBatchWrapper86_f2233 a h), (publicBatchWrapper86_f2234 a h), kzero]
  · show bnot (row a 69).isDummy * (a (.virt 13807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2235 a h), ← (publicBatchWrapper86_f2236 a h), (publicBatchWrapper86_f2237 a h), kzero]
  · show bnot (row a 69).isDummy * (a (.virt 13808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2238 a h), ← (publicBatchWrapper86_f2239 a h), (publicBatchWrapper86_f2240 a h), kzero]


theorem numberAt_69 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 69).isDummy * ((row a 69).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 39) = bnot (row a 69).isDummy := by rw [(publicBatchWrapper86_f645 a h), dummyWireEq_69 a h]
  show bnot (row a 69).isDummy * (a (.virt 13809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2241 a h), ← (publicBatchWrapper86_f2242 a h), (publicBatchWrapper86_f2243 a h), kzero]


theorem countAt_69 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 69).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 13802)).val = 32
  rw [(publicBatchWrapper86_f69 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_70 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 71 67) = (row a 70).isDummy := by
  rw [(publicBatchWrapper86_f652 a h), (publicBatchWrapper86_f650 a h), (publicBatchWrapper86_f651 a h)]; rfl


theorem dummyAt_70 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 70) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f646 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f647 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f648 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f649 a h); rw [kzero] at e; exact e


theorem assetAt_70 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 70).isDummy * ((row a 70).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 75) = bnot (row a 70).isDummy := by rw [(publicBatchWrapper86_f653 a h), dummyWireEq_70 a h]
  show bnot (row a 70).isDummy * (a (.virt 14003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2244 a h), ← (publicBatchWrapper86_f2245 a h), (publicBatchWrapper86_f2246 a h), kzero]


theorem feeAt_70 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 70).isDummy * ((row a 70).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 75) = bnot (row a 70).isDummy := by rw [(publicBatchWrapper86_f653 a h), dummyWireEq_70 a h]
  show bnot (row a 70).isDummy * (a (.virt 14004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2247 a h), ← (publicBatchWrapper86_f2248 a h), (publicBatchWrapper86_f2249 a h), kzero]


theorem blockAt_70 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 70).isDummy * ((row a 70).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 75) = bnot (row a 70).isDummy := by rw [(publicBatchWrapper86_f653 a h), dummyWireEq_70 a h]
  intro j; fin_cases j
  · show bnot (row a 70).isDummy * (a (.virt 14005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2250 a h), ← (publicBatchWrapper86_f2251 a h), (publicBatchWrapper86_f2252 a h), kzero]
  · show bnot (row a 70).isDummy * (a (.virt 14006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2253 a h), ← (publicBatchWrapper86_f2254 a h), (publicBatchWrapper86_f2255 a h), kzero]
  · show bnot (row a 70).isDummy * (a (.virt 14007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2256 a h), ← (publicBatchWrapper86_f2257 a h), (publicBatchWrapper86_f2258 a h), kzero]
  · show bnot (row a 70).isDummy * (a (.virt 14008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2259 a h), ← (publicBatchWrapper86_f2260 a h), (publicBatchWrapper86_f2261 a h), kzero]


theorem numberAt_70 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 70).isDummy * ((row a 70).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 70 75) = bnot (row a 70).isDummy := by rw [(publicBatchWrapper86_f653 a h), dummyWireEq_70 a h]
  show bnot (row a 70).isDummy * (a (.virt 14009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2262 a h), ← (publicBatchWrapper86_f2263 a h), (publicBatchWrapper86_f2264 a h), kzero]


theorem countAt_70 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 70).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 14002)).val = 32
  rw [(publicBatchWrapper86_f70 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_71 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 73 31) = (row a 71).isDummy := by
  rw [(publicBatchWrapper86_f660 a h), (publicBatchWrapper86_f658 a h), (publicBatchWrapper86_f659 a h)]; rfl


theorem dummyAt_71 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 71) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f654 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f655 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f656 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f657 a h); rw [kzero] at e; exact e


theorem assetAt_71 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 71).isDummy * ((row a 71).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 31) = bnot (row a 71).isDummy := by rw [(publicBatchWrapper86_f661 a h), dummyWireEq_71 a h]
  show bnot (row a 71).isDummy * (a (.virt 14203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2265 a h), ← (publicBatchWrapper86_f2266 a h), (publicBatchWrapper86_f2267 a h), kzero]


theorem feeAt_71 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 71).isDummy * ((row a 71).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 31) = bnot (row a 71).isDummy := by rw [(publicBatchWrapper86_f661 a h), dummyWireEq_71 a h]
  show bnot (row a 71).isDummy * (a (.virt 14204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2268 a h), ← (publicBatchWrapper86_f2269 a h), (publicBatchWrapper86_f2270 a h), kzero]


theorem blockAt_71 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 71).isDummy * ((row a 71).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 31) = bnot (row a 71).isDummy := by rw [(publicBatchWrapper86_f661 a h), dummyWireEq_71 a h]
  intro j; fin_cases j
  · show bnot (row a 71).isDummy * (a (.virt 14205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2271 a h), ← (publicBatchWrapper86_f2272 a h), (publicBatchWrapper86_f2273 a h), kzero]
  · show bnot (row a 71).isDummy * (a (.virt 14206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2274 a h), ← (publicBatchWrapper86_f2275 a h), (publicBatchWrapper86_f2276 a h), kzero]
  · show bnot (row a 71).isDummy * (a (.virt 14207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2277 a h), ← (publicBatchWrapper86_f2278 a h), (publicBatchWrapper86_f2279 a h), kzero]
  · show bnot (row a 71).isDummy * (a (.virt 14208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2280 a h), ← (publicBatchWrapper86_f2281 a h), (publicBatchWrapper86_f2282 a h), kzero]


theorem numberAt_71 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 71).isDummy * ((row a 71).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 31) = bnot (row a 71).isDummy := by rw [(publicBatchWrapper86_f661 a h), dummyWireEq_71 a h]
  show bnot (row a 71).isDummy * (a (.virt 14209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2283 a h), ← (publicBatchWrapper86_f2284 a h), (publicBatchWrapper86_f2285 a h), kzero]


theorem countAt_71 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 71).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 14202)).val = 32
  rw [(publicBatchWrapper86_f71 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_72 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 73 75) = (row a 72).isDummy := by
  rw [(publicBatchWrapper86_f668 a h), (publicBatchWrapper86_f666 a h), (publicBatchWrapper86_f667 a h)]; rfl


theorem dummyAt_72 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 72) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f662 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f663 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f664 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f665 a h); rw [kzero] at e; exact e


theorem assetAt_72 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 72).isDummy * ((row a 72).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 67) = bnot (row a 72).isDummy := by rw [(publicBatchWrapper86_f669 a h), dummyWireEq_72 a h]
  show bnot (row a 72).isDummy * (a (.virt 14403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2286 a h), ← (publicBatchWrapper86_f2287 a h), (publicBatchWrapper86_f2288 a h), kzero]


theorem feeAt_72 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 72).isDummy * ((row a 72).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 67) = bnot (row a 72).isDummy := by rw [(publicBatchWrapper86_f669 a h), dummyWireEq_72 a h]
  show bnot (row a 72).isDummy * (a (.virt 14404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2289 a h), ← (publicBatchWrapper86_f2290 a h), (publicBatchWrapper86_f2291 a h), kzero]


theorem blockAt_72 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 72).isDummy * ((row a 72).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 67) = bnot (row a 72).isDummy := by rw [(publicBatchWrapper86_f669 a h), dummyWireEq_72 a h]
  intro j; fin_cases j
  · show bnot (row a 72).isDummy * (a (.virt 14405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2292 a h), ← (publicBatchWrapper86_f2293 a h), (publicBatchWrapper86_f2294 a h), kzero]
  · show bnot (row a 72).isDummy * (a (.virt 14406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2295 a h), ← (publicBatchWrapper86_f2296 a h), (publicBatchWrapper86_f2297 a h), kzero]
  · show bnot (row a 72).isDummy * (a (.virt 14407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2298 a h), ← (publicBatchWrapper86_f2299 a h), (publicBatchWrapper86_f2300 a h), kzero]
  · show bnot (row a 72).isDummy * (a (.virt 14408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2301 a h), ← (publicBatchWrapper86_f2302 a h), (publicBatchWrapper86_f2303 a h), kzero]


theorem numberAt_72 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 72).isDummy * ((row a 72).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 72 67) = bnot (row a 72).isDummy := by rw [(publicBatchWrapper86_f669 a h), dummyWireEq_72 a h]
  show bnot (row a 72).isDummy * (a (.virt 14409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2304 a h), ← (publicBatchWrapper86_f2305 a h), (publicBatchWrapper86_f2306 a h), kzero]


theorem countAt_72 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 72).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 14402)).val = 32
  rw [(publicBatchWrapper86_f72 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_73 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 74 39) = (row a 73).isDummy := by
  rw [(publicBatchWrapper86_f676 a h), (publicBatchWrapper86_f674 a h), (publicBatchWrapper86_f675 a h)]; rfl


theorem dummyAt_73 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 73) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f670 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f671 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f672 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f673 a h); rw [kzero] at e; exact e


theorem assetAt_73 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 73).isDummy * ((row a 73).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 23) = bnot (row a 73).isDummy := by rw [(publicBatchWrapper86_f677 a h), dummyWireEq_73 a h]
  show bnot (row a 73).isDummy * (a (.virt 14603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2307 a h), ← (publicBatchWrapper86_f2308 a h), (publicBatchWrapper86_f2309 a h), kzero]


theorem feeAt_73 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 73).isDummy * ((row a 73).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 23) = bnot (row a 73).isDummy := by rw [(publicBatchWrapper86_f677 a h), dummyWireEq_73 a h]
  show bnot (row a 73).isDummy * (a (.virt 14604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2310 a h), ← (publicBatchWrapper86_f2311 a h), (publicBatchWrapper86_f2312 a h), kzero]


theorem blockAt_73 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 73).isDummy * ((row a 73).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 23) = bnot (row a 73).isDummy := by rw [(publicBatchWrapper86_f677 a h), dummyWireEq_73 a h]
  intro j; fin_cases j
  · show bnot (row a 73).isDummy * (a (.virt 14605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2313 a h), ← (publicBatchWrapper86_f2314 a h), (publicBatchWrapper86_f2315 a h), kzero]
  · show bnot (row a 73).isDummy * (a (.virt 14606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2316 a h), ← (publicBatchWrapper86_f2317 a h), (publicBatchWrapper86_f2318 a h), kzero]
  · show bnot (row a 73).isDummy * (a (.virt 14607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2319 a h), ← (publicBatchWrapper86_f2320 a h), (publicBatchWrapper86_f2321 a h), kzero]
  · show bnot (row a 73).isDummy * (a (.virt 14608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2322 a h), ← (publicBatchWrapper86_f2323 a h), (publicBatchWrapper86_f2324 a h), kzero]


theorem numberAt_73 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 73).isDummy * ((row a 73).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 23) = bnot (row a 73).isDummy := by rw [(publicBatchWrapper86_f677 a h), dummyWireEq_73 a h]
  show bnot (row a 73).isDummy * (a (.virt 14609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2325 a h), ← (publicBatchWrapper86_f2326 a h), (publicBatchWrapper86_f2327 a h), kzero]


theorem countAt_73 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 73).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 14602)).val = 32
  rw [(publicBatchWrapper86_f73 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_74 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 76 3) = (row a 74).isDummy := by
  rw [(publicBatchWrapper86_f684 a h), (publicBatchWrapper86_f682 a h), (publicBatchWrapper86_f683 a h)]; rfl


theorem dummyAt_74 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 74) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f678 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f679 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f680 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f681 a h); rw [kzero] at e; exact e


theorem assetAt_74 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 74).isDummy * ((row a 74).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 59) = bnot (row a 74).isDummy := by rw [(publicBatchWrapper86_f685 a h), dummyWireEq_74 a h]
  show bnot (row a 74).isDummy * (a (.virt 14803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2328 a h), ← (publicBatchWrapper86_f2329 a h), (publicBatchWrapper86_f2330 a h), kzero]


theorem feeAt_74 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 74).isDummy * ((row a 74).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 59) = bnot (row a 74).isDummy := by rw [(publicBatchWrapper86_f685 a h), dummyWireEq_74 a h]
  show bnot (row a 74).isDummy * (a (.virt 14804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2331 a h), ← (publicBatchWrapper86_f2332 a h), (publicBatchWrapper86_f2333 a h), kzero]


theorem blockAt_74 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 74).isDummy * ((row a 74).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 59) = bnot (row a 74).isDummy := by rw [(publicBatchWrapper86_f685 a h), dummyWireEq_74 a h]
  intro j; fin_cases j
  · show bnot (row a 74).isDummy * (a (.virt 14805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2334 a h), ← (publicBatchWrapper86_f2335 a h), (publicBatchWrapper86_f2336 a h), kzero]
  · show bnot (row a 74).isDummy * (a (.virt 14806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2337 a h), ← (publicBatchWrapper86_f2338 a h), (publicBatchWrapper86_f2339 a h), kzero]
  · show bnot (row a 74).isDummy * (a (.virt 14807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2340 a h), ← (publicBatchWrapper86_f2341 a h), (publicBatchWrapper86_f2342 a h), kzero]
  · show bnot (row a 74).isDummy * (a (.virt 14808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2343 a h), ← (publicBatchWrapper86_f2344 a h), (publicBatchWrapper86_f2345 a h), kzero]


theorem numberAt_74 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 74).isDummy * ((row a 74).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 75 59) = bnot (row a 74).isDummy := by rw [(publicBatchWrapper86_f685 a h), dummyWireEq_74 a h]
  show bnot (row a 74).isDummy * (a (.virt 14809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2346 a h), ← (publicBatchWrapper86_f2347 a h), (publicBatchWrapper86_f2348 a h), kzero]


theorem countAt_74 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 74).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 14802)).val = 32
  rw [(publicBatchWrapper86_f74 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_75 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 76 47) = (row a 75).isDummy := by
  rw [(publicBatchWrapper86_f692 a h), (publicBatchWrapper86_f690 a h), (publicBatchWrapper86_f691 a h)]; rfl


theorem dummyAt_75 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 75) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f686 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f687 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f688 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f689 a h); rw [kzero] at e; exact e


theorem assetAt_75 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 75).isDummy * ((row a 75).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 15) = bnot (row a 75).isDummy := by rw [(publicBatchWrapper86_f693 a h), dummyWireEq_75 a h]
  show bnot (row a 75).isDummy * (a (.virt 15003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2349 a h), ← (publicBatchWrapper86_f2350 a h), (publicBatchWrapper86_f2351 a h), kzero]


theorem feeAt_75 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 75).isDummy * ((row a 75).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 15) = bnot (row a 75).isDummy := by rw [(publicBatchWrapper86_f693 a h), dummyWireEq_75 a h]
  show bnot (row a 75).isDummy * (a (.virt 15004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2352 a h), ← (publicBatchWrapper86_f2353 a h), (publicBatchWrapper86_f2354 a h), kzero]


theorem blockAt_75 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 75).isDummy * ((row a 75).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 15) = bnot (row a 75).isDummy := by rw [(publicBatchWrapper86_f693 a h), dummyWireEq_75 a h]
  intro j; fin_cases j
  · show bnot (row a 75).isDummy * (a (.virt 15005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2355 a h), ← (publicBatchWrapper86_f2356 a h), (publicBatchWrapper86_f2357 a h), kzero]
  · show bnot (row a 75).isDummy * (a (.virt 15006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2358 a h), ← (publicBatchWrapper86_f2359 a h), (publicBatchWrapper86_f2360 a h), kzero]
  · show bnot (row a 75).isDummy * (a (.virt 15007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2361 a h), ← (publicBatchWrapper86_f2362 a h), (publicBatchWrapper86_f2363 a h), kzero]
  · show bnot (row a 75).isDummy * (a (.virt 15008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2364 a h), ← (publicBatchWrapper86_f2365 a h), (publicBatchWrapper86_f2366 a h), kzero]


theorem numberAt_75 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 75).isDummy * ((row a 75).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 15) = bnot (row a 75).isDummy := by rw [(publicBatchWrapper86_f693 a h), dummyWireEq_75 a h]
  show bnot (row a 75).isDummy * (a (.virt 15009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2367 a h), ← (publicBatchWrapper86_f2368 a h), (publicBatchWrapper86_f2369 a h), kzero]


theorem countAt_75 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 75).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 15002)).val = 32
  rw [(publicBatchWrapper86_f75 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_76 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 78 11) = (row a 76).isDummy := by
  rw [(publicBatchWrapper86_f700 a h), (publicBatchWrapper86_f698 a h), (publicBatchWrapper86_f699 a h)]; rfl


theorem dummyAt_76 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 76) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f694 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f695 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f696 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f697 a h); rw [kzero] at e; exact e


theorem assetAt_76 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 76).isDummy * ((row a 76).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 51) = bnot (row a 76).isDummy := by rw [(publicBatchWrapper86_f701 a h), dummyWireEq_76 a h]
  show bnot (row a 76).isDummy * (a (.virt 15203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2370 a h), ← (publicBatchWrapper86_f2371 a h), (publicBatchWrapper86_f2372 a h), kzero]


theorem feeAt_76 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 76).isDummy * ((row a 76).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 51) = bnot (row a 76).isDummy := by rw [(publicBatchWrapper86_f701 a h), dummyWireEq_76 a h]
  show bnot (row a 76).isDummy * (a (.virt 15204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2373 a h), ← (publicBatchWrapper86_f2374 a h), (publicBatchWrapper86_f2375 a h), kzero]


theorem blockAt_76 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 76).isDummy * ((row a 76).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 51) = bnot (row a 76).isDummy := by rw [(publicBatchWrapper86_f701 a h), dummyWireEq_76 a h]
  intro j; fin_cases j
  · show bnot (row a 76).isDummy * (a (.virt 15205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2376 a h), ← (publicBatchWrapper86_f2377 a h), (publicBatchWrapper86_f2378 a h), kzero]
  · show bnot (row a 76).isDummy * (a (.virt 15206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2379 a h), ← (publicBatchWrapper86_f2380 a h), (publicBatchWrapper86_f2381 a h), kzero]
  · show bnot (row a 76).isDummy * (a (.virt 15207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2382 a h), ← (publicBatchWrapper86_f2383 a h), (publicBatchWrapper86_f2384 a h), kzero]
  · show bnot (row a 76).isDummy * (a (.virt 15208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2385 a h), ← (publicBatchWrapper86_f2386 a h), (publicBatchWrapper86_f2387 a h), kzero]


theorem numberAt_76 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 76).isDummy * ((row a 76).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 77 51) = bnot (row a 76).isDummy := by rw [(publicBatchWrapper86_f701 a h), dummyWireEq_76 a h]
  show bnot (row a 76).isDummy * (a (.virt 15209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2388 a h), ← (publicBatchWrapper86_f2389 a h), (publicBatchWrapper86_f2390 a h), kzero]


theorem countAt_76 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 76).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 15202)).val = 32
  rw [(publicBatchWrapper86_f76 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_77 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 78 55) = (row a 77).isDummy := by
  rw [(publicBatchWrapper86_f708 a h), (publicBatchWrapper86_f706 a h), (publicBatchWrapper86_f707 a h)]; rfl


theorem dummyAt_77 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 77) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f702 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f703 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f704 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f705 a h); rw [kzero] at e; exact e


theorem assetAt_77 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 77).isDummy * ((row a 77).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 7) = bnot (row a 77).isDummy := by rw [(publicBatchWrapper86_f709 a h), dummyWireEq_77 a h]
  show bnot (row a 77).isDummy * (a (.virt 15403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2391 a h), ← (publicBatchWrapper86_f2392 a h), (publicBatchWrapper86_f2393 a h), kzero]


theorem feeAt_77 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 77).isDummy * ((row a 77).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 7) = bnot (row a 77).isDummy := by rw [(publicBatchWrapper86_f709 a h), dummyWireEq_77 a h]
  show bnot (row a 77).isDummy * (a (.virt 15404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2394 a h), ← (publicBatchWrapper86_f2395 a h), (publicBatchWrapper86_f2396 a h), kzero]


theorem blockAt_77 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 77).isDummy * ((row a 77).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 7) = bnot (row a 77).isDummy := by rw [(publicBatchWrapper86_f709 a h), dummyWireEq_77 a h]
  intro j; fin_cases j
  · show bnot (row a 77).isDummy * (a (.virt 15405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2397 a h), ← (publicBatchWrapper86_f2398 a h), (publicBatchWrapper86_f2399 a h), kzero]
  · show bnot (row a 77).isDummy * (a (.virt 15406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2400 a h), ← (publicBatchWrapper86_f2401 a h), (publicBatchWrapper86_f2402 a h), kzero]
  · show bnot (row a 77).isDummy * (a (.virt 15407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2403 a h), ← (publicBatchWrapper86_f2404 a h), (publicBatchWrapper86_f2405 a h), kzero]
  · show bnot (row a 77).isDummy * (a (.virt 15408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2406 a h), ← (publicBatchWrapper86_f2407 a h), (publicBatchWrapper86_f2408 a h), kzero]


theorem numberAt_77 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 77).isDummy * ((row a 77).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 7) = bnot (row a 77).isDummy := by rw [(publicBatchWrapper86_f709 a h), dummyWireEq_77 a h]
  show bnot (row a 77).isDummy * (a (.virt 15409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2409 a h), ← (publicBatchWrapper86_f2410 a h), (publicBatchWrapper86_f2411 a h), kzero]


theorem countAt_77 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 77).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 15402)).val = 32
  rw [(publicBatchWrapper86_f77 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_78 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 19) = (row a 78).isDummy := by
  rw [(publicBatchWrapper86_f716 a h), (publicBatchWrapper86_f714 a h), (publicBatchWrapper86_f715 a h)]; rfl


theorem dummyAt_78 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 78) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f710 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f711 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f712 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f713 a h); rw [kzero] at e; exact e


theorem assetAt_78 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 78).isDummy * ((row a 78).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 43) = bnot (row a 78).isDummy := by rw [(publicBatchWrapper86_f717 a h), dummyWireEq_78 a h]
  show bnot (row a 78).isDummy * (a (.virt 15603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2412 a h), ← (publicBatchWrapper86_f2413 a h), (publicBatchWrapper86_f2414 a h), kzero]


theorem feeAt_78 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 78).isDummy * ((row a 78).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 43) = bnot (row a 78).isDummy := by rw [(publicBatchWrapper86_f717 a h), dummyWireEq_78 a h]
  show bnot (row a 78).isDummy * (a (.virt 15604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2415 a h), ← (publicBatchWrapper86_f2416 a h), (publicBatchWrapper86_f2417 a h), kzero]


theorem blockAt_78 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 78).isDummy * ((row a 78).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 43) = bnot (row a 78).isDummy := by rw [(publicBatchWrapper86_f717 a h), dummyWireEq_78 a h]
  intro j; fin_cases j
  · show bnot (row a 78).isDummy * (a (.virt 15605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2418 a h), ← (publicBatchWrapper86_f2419 a h), (publicBatchWrapper86_f2420 a h), kzero]
  · show bnot (row a 78).isDummy * (a (.virt 15606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2421 a h), ← (publicBatchWrapper86_f2422 a h), (publicBatchWrapper86_f2423 a h), kzero]
  · show bnot (row a 78).isDummy * (a (.virt 15607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2424 a h), ← (publicBatchWrapper86_f2425 a h), (publicBatchWrapper86_f2426 a h), kzero]
  · show bnot (row a 78).isDummy * (a (.virt 15608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2427 a h), ← (publicBatchWrapper86_f2428 a h), (publicBatchWrapper86_f2429 a h), kzero]


theorem numberAt_78 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 78).isDummy * ((row a 78).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 43) = bnot (row a 78).isDummy := by rw [(publicBatchWrapper86_f717 a h), dummyWireEq_78 a h]
  show bnot (row a 78).isDummy * (a (.virt 15609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2430 a h), ← (publicBatchWrapper86_f2431 a h), (publicBatchWrapper86_f2432 a h), kzero]


theorem countAt_78 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 78).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 15602)).val = 32
  rw [(publicBatchWrapper86_f78 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_79 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 80 63) = (row a 79).isDummy := by
  rw [(publicBatchWrapper86_f724 a h), (publicBatchWrapper86_f722 a h), (publicBatchWrapper86_f723 a h)]; rfl


theorem dummyAt_79 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 79) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f718 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f719 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f720 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f721 a h); rw [kzero] at e; exact e


theorem assetAt_79 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 79).isDummy * ((row a 79).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 79) = bnot (row a 79).isDummy := by rw [(publicBatchWrapper86_f725 a h), dummyWireEq_79 a h]
  show bnot (row a 79).isDummy * (a (.virt 15803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2433 a h), ← (publicBatchWrapper86_f2434 a h), (publicBatchWrapper86_f2435 a h), kzero]


theorem feeAt_79 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 79).isDummy * ((row a 79).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 79) = bnot (row a 79).isDummy := by rw [(publicBatchWrapper86_f725 a h), dummyWireEq_79 a h]
  show bnot (row a 79).isDummy * (a (.virt 15804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2436 a h), ← (publicBatchWrapper86_f2437 a h), (publicBatchWrapper86_f2438 a h), kzero]


theorem blockAt_79 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 79).isDummy * ((row a 79).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 79) = bnot (row a 79).isDummy := by rw [(publicBatchWrapper86_f725 a h), dummyWireEq_79 a h]
  intro j; fin_cases j
  · show bnot (row a 79).isDummy * (a (.virt 15805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2439 a h), ← (publicBatchWrapper86_f2440 a h), (publicBatchWrapper86_f2441 a h), kzero]
  · show bnot (row a 79).isDummy * (a (.virt 15806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2442 a h), ← (publicBatchWrapper86_f2443 a h), (publicBatchWrapper86_f2444 a h), kzero]
  · show bnot (row a 79).isDummy * (a (.virt 15807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2445 a h), ← (publicBatchWrapper86_f2446 a h), (publicBatchWrapper86_f2447 a h), kzero]
  · show bnot (row a 79).isDummy * (a (.virt 15808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2448 a h), ← (publicBatchWrapper86_f2449 a h), (publicBatchWrapper86_f2450 a h), kzero]


theorem numberAt_79 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 79).isDummy * ((row a 79).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 79 79) = bnot (row a 79).isDummy := by rw [(publicBatchWrapper86_f725 a h), dummyWireEq_79 a h]
  show bnot (row a 79).isDummy * (a (.virt 15809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2451 a h), ← (publicBatchWrapper86_f2452 a h), (publicBatchWrapper86_f2453 a h), kzero]


theorem countAt_79 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 79).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 15802)).val = 32
  rw [(publicBatchWrapper86_f79 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_80 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 27) = (row a 80).isDummy := by
  rw [(publicBatchWrapper86_f732 a h), (publicBatchWrapper86_f730 a h), (publicBatchWrapper86_f731 a h)]; rfl


theorem dummyAt_80 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 80) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f726 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f727 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f728 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f729 a h); rw [kzero] at e; exact e


theorem assetAt_80 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 80).isDummy * ((row a 80).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 35) = bnot (row a 80).isDummy := by rw [(publicBatchWrapper86_f733 a h), dummyWireEq_80 a h]
  show bnot (row a 80).isDummy * (a (.virt 16003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2454 a h), ← (publicBatchWrapper86_f2455 a h), (publicBatchWrapper86_f2456 a h), kzero]


theorem feeAt_80 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 80).isDummy * ((row a 80).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 35) = bnot (row a 80).isDummy := by rw [(publicBatchWrapper86_f733 a h), dummyWireEq_80 a h]
  show bnot (row a 80).isDummy * (a (.virt 16004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2457 a h), ← (publicBatchWrapper86_f2458 a h), (publicBatchWrapper86_f2459 a h), kzero]


theorem blockAt_80 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 80).isDummy * ((row a 80).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 35) = bnot (row a 80).isDummy := by rw [(publicBatchWrapper86_f733 a h), dummyWireEq_80 a h]
  intro j; fin_cases j
  · show bnot (row a 80).isDummy * (a (.virt 16005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2460 a h), ← (publicBatchWrapper86_f2461 a h), (publicBatchWrapper86_f2462 a h), kzero]
  · show bnot (row a 80).isDummy * (a (.virt 16006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2463 a h), ← (publicBatchWrapper86_f2464 a h), (publicBatchWrapper86_f2465 a h), kzero]
  · show bnot (row a 80).isDummy * (a (.virt 16007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2466 a h), ← (publicBatchWrapper86_f2467 a h), (publicBatchWrapper86_f2468 a h), kzero]
  · show bnot (row a 80).isDummy * (a (.virt 16008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2469 a h), ← (publicBatchWrapper86_f2470 a h), (publicBatchWrapper86_f2471 a h), kzero]


theorem numberAt_80 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 80).isDummy * ((row a 80).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 35) = bnot (row a 80).isDummy := by rw [(publicBatchWrapper86_f733 a h), dummyWireEq_80 a h]
  show bnot (row a 80).isDummy * (a (.virt 16009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2472 a h), ← (publicBatchWrapper86_f2473 a h), (publicBatchWrapper86_f2474 a h), kzero]


theorem countAt_80 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 80).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 16002)).val = 32
  rw [(publicBatchWrapper86_f80 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_81 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 82 71) = (row a 81).isDummy := by
  rw [(publicBatchWrapper86_f740 a h), (publicBatchWrapper86_f738 a h), (publicBatchWrapper86_f739 a h)]; rfl


theorem dummyAt_81 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 81) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f734 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f735 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f736 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f737 a h); rw [kzero] at e; exact e


theorem assetAt_81 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 81).isDummy * ((row a 81).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 71) = bnot (row a 81).isDummy := by rw [(publicBatchWrapper86_f741 a h), dummyWireEq_81 a h]
  show bnot (row a 81).isDummy * (a (.virt 16203) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2475 a h), ← (publicBatchWrapper86_f2476 a h), (publicBatchWrapper86_f2477 a h), kzero]


theorem feeAt_81 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 81).isDummy * ((row a 81).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 71) = bnot (row a 81).isDummy := by rw [(publicBatchWrapper86_f741 a h), dummyWireEq_81 a h]
  show bnot (row a 81).isDummy * (a (.virt 16204) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2478 a h), ← (publicBatchWrapper86_f2479 a h), (publicBatchWrapper86_f2480 a h), kzero]


theorem blockAt_81 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 81).isDummy * ((row a 81).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 71) = bnot (row a 81).isDummy := by rw [(publicBatchWrapper86_f741 a h), dummyWireEq_81 a h]
  intro j; fin_cases j
  · show bnot (row a 81).isDummy * (a (.virt 16205) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2481 a h), ← (publicBatchWrapper86_f2482 a h), (publicBatchWrapper86_f2483 a h), kzero]
  · show bnot (row a 81).isDummy * (a (.virt 16206) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2484 a h), ← (publicBatchWrapper86_f2485 a h), (publicBatchWrapper86_f2486 a h), kzero]
  · show bnot (row a 81).isDummy * (a (.virt 16207) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2487 a h), ← (publicBatchWrapper86_f2488 a h), (publicBatchWrapper86_f2489 a h), kzero]
  · show bnot (row a 81).isDummy * (a (.virt 16208) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2490 a h), ← (publicBatchWrapper86_f2491 a h), (publicBatchWrapper86_f2492 a h), kzero]


theorem numberAt_81 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 81).isDummy * ((row a 81).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 81 71) = bnot (row a 81).isDummy := by rw [(publicBatchWrapper86_f741 a h), dummyWireEq_81 a h]
  show bnot (row a 81).isDummy * (a (.virt 16209) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2493 a h), ← (publicBatchWrapper86_f2494 a h), (publicBatchWrapper86_f2495 a h), kzero]


theorem countAt_81 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 81).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 16202)).val = 32
  rw [(publicBatchWrapper86_f81 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_82 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 35) = (row a 82).isDummy := by
  rw [(publicBatchWrapper86_f748 a h), (publicBatchWrapper86_f746 a h), (publicBatchWrapper86_f747 a h)]; rfl


theorem dummyAt_82 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 82) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f742 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f743 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f744 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f745 a h); rw [kzero] at e; exact e


theorem assetAt_82 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 82).isDummy * ((row a 82).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 27) = bnot (row a 82).isDummy := by rw [(publicBatchWrapper86_f749 a h), dummyWireEq_82 a h]
  show bnot (row a 82).isDummy * (a (.virt 16403) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2496 a h), ← (publicBatchWrapper86_f2497 a h), (publicBatchWrapper86_f2498 a h), kzero]


theorem feeAt_82 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 82).isDummy * ((row a 82).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 27) = bnot (row a 82).isDummy := by rw [(publicBatchWrapper86_f749 a h), dummyWireEq_82 a h]
  show bnot (row a 82).isDummy * (a (.virt 16404) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2499 a h), ← (publicBatchWrapper86_f2500 a h), (publicBatchWrapper86_f2501 a h), kzero]


theorem blockAt_82 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 82).isDummy * ((row a 82).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 27) = bnot (row a 82).isDummy := by rw [(publicBatchWrapper86_f749 a h), dummyWireEq_82 a h]
  intro j; fin_cases j
  · show bnot (row a 82).isDummy * (a (.virt 16405) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2502 a h), ← (publicBatchWrapper86_f2503 a h), (publicBatchWrapper86_f2504 a h), kzero]
  · show bnot (row a 82).isDummy * (a (.virt 16406) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2505 a h), ← (publicBatchWrapper86_f2506 a h), (publicBatchWrapper86_f2507 a h), kzero]
  · show bnot (row a 82).isDummy * (a (.virt 16407) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2508 a h), ← (publicBatchWrapper86_f2509 a h), (publicBatchWrapper86_f2510 a h), kzero]
  · show bnot (row a 82).isDummy * (a (.virt 16408) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2511 a h), ← (publicBatchWrapper86_f2512 a h), (publicBatchWrapper86_f2513 a h), kzero]


theorem numberAt_82 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 82).isDummy * ((row a 82).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 27) = bnot (row a 82).isDummy := by rw [(publicBatchWrapper86_f749 a h), dummyWireEq_82 a h]
  show bnot (row a 82).isDummy * (a (.virt 16409) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2514 a h), ← (publicBatchWrapper86_f2515 a h), (publicBatchWrapper86_f2516 a h), kzero]


theorem countAt_82 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 82).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 16402)).val = 32
  rw [(publicBatchWrapper86_f82 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_83 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 84 79) = (row a 83).isDummy := by
  rw [(publicBatchWrapper86_f756 a h), (publicBatchWrapper86_f754 a h), (publicBatchWrapper86_f755 a h)]; rfl


theorem dummyAt_83 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 83) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f750 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f751 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f752 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f753 a h); rw [kzero] at e; exact e


theorem assetAt_83 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 83).isDummy * ((row a 83).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 63) = bnot (row a 83).isDummy := by rw [(publicBatchWrapper86_f757 a h), dummyWireEq_83 a h]
  show bnot (row a 83).isDummy * (a (.virt 16603) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2517 a h), ← (publicBatchWrapper86_f2518 a h), (publicBatchWrapper86_f2519 a h), kzero]


theorem feeAt_83 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 83).isDummy * ((row a 83).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 63) = bnot (row a 83).isDummy := by rw [(publicBatchWrapper86_f757 a h), dummyWireEq_83 a h]
  show bnot (row a 83).isDummy * (a (.virt 16604) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2520 a h), ← (publicBatchWrapper86_f2521 a h), (publicBatchWrapper86_f2522 a h), kzero]


theorem blockAt_83 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 83).isDummy * ((row a 83).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 63) = bnot (row a 83).isDummy := by rw [(publicBatchWrapper86_f757 a h), dummyWireEq_83 a h]
  intro j; fin_cases j
  · show bnot (row a 83).isDummy * (a (.virt 16605) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2523 a h), ← (publicBatchWrapper86_f2524 a h), (publicBatchWrapper86_f2525 a h), kzero]
  · show bnot (row a 83).isDummy * (a (.virt 16606) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2526 a h), ← (publicBatchWrapper86_f2527 a h), (publicBatchWrapper86_f2528 a h), kzero]
  · show bnot (row a 83).isDummy * (a (.virt 16607) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2529 a h), ← (publicBatchWrapper86_f2530 a h), (publicBatchWrapper86_f2531 a h), kzero]
  · show bnot (row a 83).isDummy * (a (.virt 16608) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2532 a h), ← (publicBatchWrapper86_f2533 a h), (publicBatchWrapper86_f2534 a h), kzero]


theorem numberAt_83 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 83).isDummy * ((row a 83).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 83 63) = bnot (row a 83).isDummy := by rw [(publicBatchWrapper86_f757 a h), dummyWireEq_83 a h]
  show bnot (row a 83).isDummy * (a (.virt 16609) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2535 a h), ← (publicBatchWrapper86_f2536 a h), (publicBatchWrapper86_f2537 a h), kzero]


theorem countAt_83 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 83).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 16602)).val = 32
  rw [(publicBatchWrapper86_f83 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_84 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 85 43) = (row a 84).isDummy := by
  rw [(publicBatchWrapper86_f764 a h), (publicBatchWrapper86_f762 a h), (publicBatchWrapper86_f763 a h)]; rfl


theorem dummyAt_84 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 84) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f758 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f759 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f760 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f761 a h); rw [kzero] at e; exact e


theorem assetAt_84 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 84).isDummy * ((row a 84).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 19) = bnot (row a 84).isDummy := by rw [(publicBatchWrapper86_f765 a h), dummyWireEq_84 a h]
  show bnot (row a 84).isDummy * (a (.virt 16803) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2538 a h), ← (publicBatchWrapper86_f2539 a h), (publicBatchWrapper86_f2540 a h), kzero]


theorem feeAt_84 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 84).isDummy * ((row a 84).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 19) = bnot (row a 84).isDummy := by rw [(publicBatchWrapper86_f765 a h), dummyWireEq_84 a h]
  show bnot (row a 84).isDummy * (a (.virt 16804) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2541 a h), ← (publicBatchWrapper86_f2542 a h), (publicBatchWrapper86_f2543 a h), kzero]


theorem blockAt_84 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 84).isDummy * ((row a 84).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 19) = bnot (row a 84).isDummy := by rw [(publicBatchWrapper86_f765 a h), dummyWireEq_84 a h]
  intro j; fin_cases j
  · show bnot (row a 84).isDummy * (a (.virt 16805) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2544 a h), ← (publicBatchWrapper86_f2545 a h), (publicBatchWrapper86_f2546 a h), kzero]
  · show bnot (row a 84).isDummy * (a (.virt 16806) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2547 a h), ← (publicBatchWrapper86_f2548 a h), (publicBatchWrapper86_f2549 a h), kzero]
  · show bnot (row a 84).isDummy * (a (.virt 16807) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2550 a h), ← (publicBatchWrapper86_f2551 a h), (publicBatchWrapper86_f2552 a h), kzero]
  · show bnot (row a 84).isDummy * (a (.virt 16808) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2553 a h), ← (publicBatchWrapper86_f2554 a h), (publicBatchWrapper86_f2555 a h), kzero]


theorem numberAt_84 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 84).isDummy * ((row a 84).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 19) = bnot (row a 84).isDummy := by rw [(publicBatchWrapper86_f765 a h), dummyWireEq_84 a h]
  show bnot (row a 84).isDummy * (a (.virt 16809) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2556 a h), ← (publicBatchWrapper86_f2557 a h), (publicBatchWrapper86_f2558 a h), kzero]


theorem countAt_84 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 84).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 16802)).val = 32
  rw [(publicBatchWrapper86_f84 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem dummyWireEq_85 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 87 7) = (row a 85).isDummy := by
  rw [(publicBatchWrapper86_f772 a h), (publicBatchWrapper86_f770 a h), (publicBatchWrapper86_f771 a h)]; rfl


theorem dummyAt_85 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    DummyCheck (row a 85) := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · have e := (publicBatchWrapper86_f766 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f767 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f768 a h); rw [kzero] at e; exact e
  · have e := (publicBatchWrapper86_f769 a h); rw [kzero] at e; exact e


theorem assetAt_85 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 85).isDummy * ((row a 85).assetId - a (.virt 17206)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 55) = bnot (row a 85).isDummy := by rw [(publicBatchWrapper86_f773 a h), dummyWireEq_85 a h]
  show bnot (row a 85).isDummy * (a (.virt 17003) - a (.virt 17206)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2559 a h), ← (publicBatchWrapper86_f2560 a h), (publicBatchWrapper86_f2561 a h), kzero]


theorem feeAt_85 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 85).isDummy * ((row a 85).fee - a (.virt 17207)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 55) = bnot (row a 85).isDummy := by rw [(publicBatchWrapper86_f773 a h), dummyWireEq_85 a h]
  show bnot (row a 85).isDummy * (a (.virt 17004) - a (.virt 17207)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2562 a h), ← (publicBatchWrapper86_f2563 a h), (publicBatchWrapper86_f2564 a h), kzero]


theorem blockAt_85 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, bnot (row a 85).isDummy * ((row a 85).blockHash j - blockRef a j) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 55) = bnot (row a 85).isDummy := by rw [(publicBatchWrapper86_f773 a h), dummyWireEq_85 a h]
  intro j; fin_cases j
  · show bnot (row a 85).isDummy * (a (.virt 17005) - a (.virt 17208)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2565 a h), ← (publicBatchWrapper86_f2566 a h), (publicBatchWrapper86_f2567 a h), kzero]
  · show bnot (row a 85).isDummy * (a (.virt 17006) - a (.virt 17209)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2568 a h), ← (publicBatchWrapper86_f2569 a h), (publicBatchWrapper86_f2570 a h), kzero]
  · show bnot (row a 85).isDummy * (a (.virt 17007) - a (.virt 17210)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2571 a h), ← (publicBatchWrapper86_f2572 a h), (publicBatchWrapper86_f2573 a h), kzero]
  · show bnot (row a 85).isDummy * (a (.virt 17008) - a (.virt 17211)) = 0
    rw [← hr, ← (publicBatchWrapper86_f2574 a h), ← (publicBatchWrapper86_f2575 a h), (publicBatchWrapper86_f2576 a h), kzero]


theorem numberAt_85 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    bnot (row a 85).isDummy * ((row a 85).blockNumber - a (.virt 17212)) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hr : a (.wire 86 55) = bnot (row a 85).isDummy := by rw [(publicBatchWrapper86_f773 a h), dummyWireEq_85 a h]
  show bnot (row a 85).isDummy * (a (.virt 17009) - a (.virt 17212)) = 0
  rw [← hr, ← (publicBatchWrapper86_f2577 a h), ← (publicBatchWrapper86_f2578 a h), (publicBatchWrapper86_f2579 a h), kzero]


theorem countAt_85 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a)
    (hpg : WormholeSpec.goldilocks ≤ p) :
    (inner a 85).numExitSlots = 32 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  have hc : (32 : ℕ) < p := lt_of_lt_of_le (by decide) hpg
  show (a (.virt 17002)).val = 32
  rw [(publicBatchWrapper86_f85 a h), kslots, ← Nat.cast_ofNat, ZMod.val_natCast_of_lt hc]


theorem allDummy_eq (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 151 35) = allDummyF (rows a) := by
  unfold allDummyF rows
  simp only [List.map_cons, List.map_nil, List.foldl_cons, List.foldl_nil]
  rw [(publicBatchWrapper86_f2664 a h)]
  rw [(publicBatchWrapper86_f2663 a h)]
  rw [(publicBatchWrapper86_f2662 a h)]
  rw [(publicBatchWrapper86_f2661 a h)]
  rw [(publicBatchWrapper86_f2660 a h)]
  rw [(publicBatchWrapper86_f2659 a h)]
  rw [(publicBatchWrapper86_f2658 a h)]
  rw [(publicBatchWrapper86_f2657 a h)]
  rw [(publicBatchWrapper86_f2656 a h)]
  rw [(publicBatchWrapper86_f2655 a h)]
  rw [(publicBatchWrapper86_f2654 a h)]
  rw [(publicBatchWrapper86_f2653 a h)]
  rw [(publicBatchWrapper86_f2652 a h)]
  rw [(publicBatchWrapper86_f2651 a h)]
  rw [(publicBatchWrapper86_f2650 a h)]
  rw [(publicBatchWrapper86_f2649 a h)]
  rw [(publicBatchWrapper86_f2648 a h)]
  rw [(publicBatchWrapper86_f2647 a h)]
  rw [(publicBatchWrapper86_f2646 a h)]
  rw [(publicBatchWrapper86_f2645 a h)]
  rw [(publicBatchWrapper86_f2644 a h)]
  rw [(publicBatchWrapper86_f2643 a h)]
  rw [(publicBatchWrapper86_f2642 a h)]
  rw [(publicBatchWrapper86_f2641 a h)]
  rw [(publicBatchWrapper86_f2640 a h)]
  rw [(publicBatchWrapper86_f2639 a h)]
  rw [(publicBatchWrapper86_f2638 a h)]
  rw [(publicBatchWrapper86_f2637 a h)]
  rw [(publicBatchWrapper86_f2636 a h)]
  rw [(publicBatchWrapper86_f2635 a h)]
  rw [(publicBatchWrapper86_f2634 a h)]
  rw [(publicBatchWrapper86_f2633 a h)]
  rw [(publicBatchWrapper86_f2632 a h)]
  rw [(publicBatchWrapper86_f2631 a h)]
  rw [(publicBatchWrapper86_f2630 a h)]
  rw [(publicBatchWrapper86_f2629 a h)]
  rw [(publicBatchWrapper86_f2628 a h)]
  rw [(publicBatchWrapper86_f2627 a h)]
  rw [(publicBatchWrapper86_f2626 a h)]
  rw [(publicBatchWrapper86_f2625 a h)]
  rw [(publicBatchWrapper86_f2624 a h)]
  rw [(publicBatchWrapper86_f2623 a h)]
  rw [(publicBatchWrapper86_f2622 a h)]
  rw [(publicBatchWrapper86_f2621 a h)]
  rw [(publicBatchWrapper86_f2620 a h)]
  rw [(publicBatchWrapper86_f2619 a h)]
  rw [(publicBatchWrapper86_f2618 a h)]
  rw [(publicBatchWrapper86_f2617 a h)]
  rw [(publicBatchWrapper86_f2616 a h)]
  rw [(publicBatchWrapper86_f2615 a h)]
  rw [(publicBatchWrapper86_f2614 a h)]
  rw [(publicBatchWrapper86_f2613 a h)]
  rw [(publicBatchWrapper86_f2612 a h)]
  rw [(publicBatchWrapper86_f2611 a h)]
  rw [(publicBatchWrapper86_f2610 a h)]
  rw [(publicBatchWrapper86_f2609 a h)]
  rw [(publicBatchWrapper86_f2608 a h)]
  rw [(publicBatchWrapper86_f2607 a h)]
  rw [(publicBatchWrapper86_f2606 a h)]
  rw [(publicBatchWrapper86_f2605 a h)]
  rw [(publicBatchWrapper86_f2604 a h)]
  rw [(publicBatchWrapper86_f2603 a h)]
  rw [(publicBatchWrapper86_f2602 a h)]
  rw [(publicBatchWrapper86_f2601 a h)]
  rw [(publicBatchWrapper86_f2600 a h)]
  rw [(publicBatchWrapper86_f2599 a h)]
  rw [(publicBatchWrapper86_f2598 a h)]
  rw [(publicBatchWrapper86_f2597 a h)]
  rw [(publicBatchWrapper86_f2596 a h)]
  rw [(publicBatchWrapper86_f2595 a h)]
  rw [(publicBatchWrapper86_f2594 a h)]
  rw [(publicBatchWrapper86_f2593 a h)]
  rw [(publicBatchWrapper86_f2592 a h)]
  rw [(publicBatchWrapper86_f2591 a h)]
  rw [(publicBatchWrapper86_f2590 a h)]
  rw [(publicBatchWrapper86_f2589 a h)]
  rw [(publicBatchWrapper86_f2588 a h)]
  rw [(publicBatchWrapper86_f2587 a h)]
  rw [(publicBatchWrapper86_f2586 a h)]
  rw [(publicBatchWrapper86_f2585 a h)]
  rw [(publicBatchWrapper86_f2584 a h)]
  rw [(publicBatchWrapper86_f2583 a h)]
  rw [(publicBatchWrapper86_f2582 a h)]
  rw [(publicBatchWrapper86_f2581 a h)]
  rw [(publicBatchWrapper86_f2580 a h)]
  rw [dummyWireEq_0 a h]
  rw [dummyWireEq_1 a h]
  rw [dummyWireEq_2 a h]
  rw [dummyWireEq_3 a h]
  rw [dummyWireEq_4 a h]
  rw [dummyWireEq_5 a h]
  rw [dummyWireEq_6 a h]
  rw [dummyWireEq_7 a h]
  rw [dummyWireEq_8 a h]
  rw [dummyWireEq_9 a h]
  rw [dummyWireEq_10 a h]
  rw [dummyWireEq_11 a h]
  rw [dummyWireEq_12 a h]
  rw [dummyWireEq_13 a h]
  rw [dummyWireEq_14 a h]
  rw [dummyWireEq_15 a h]
  rw [dummyWireEq_16 a h]
  rw [dummyWireEq_17 a h]
  rw [dummyWireEq_18 a h]
  rw [dummyWireEq_19 a h]
  rw [dummyWireEq_20 a h]
  rw [dummyWireEq_21 a h]
  rw [dummyWireEq_22 a h]
  rw [dummyWireEq_23 a h]
  rw [dummyWireEq_24 a h]
  rw [dummyWireEq_25 a h]
  rw [dummyWireEq_26 a h]
  rw [dummyWireEq_27 a h]
  rw [dummyWireEq_28 a h]
  rw [dummyWireEq_29 a h]
  rw [dummyWireEq_30 a h]
  rw [dummyWireEq_31 a h]
  rw [dummyWireEq_32 a h]
  rw [dummyWireEq_33 a h]
  rw [dummyWireEq_34 a h]
  rw [dummyWireEq_35 a h]
  rw [dummyWireEq_36 a h]
  rw [dummyWireEq_37 a h]
  rw [dummyWireEq_38 a h]
  rw [dummyWireEq_39 a h]
  rw [dummyWireEq_40 a h]
  rw [dummyWireEq_41 a h]
  rw [dummyWireEq_42 a h]
  rw [dummyWireEq_43 a h]
  rw [dummyWireEq_44 a h]
  rw [dummyWireEq_45 a h]
  rw [dummyWireEq_46 a h]
  rw [dummyWireEq_47 a h]
  rw [dummyWireEq_48 a h]
  rw [dummyWireEq_49 a h]
  rw [dummyWireEq_50 a h]
  rw [dummyWireEq_51 a h]
  rw [dummyWireEq_52 a h]
  rw [dummyWireEq_53 a h]
  rw [dummyWireEq_54 a h]
  rw [dummyWireEq_55 a h]
  rw [dummyWireEq_56 a h]
  rw [dummyWireEq_57 a h]
  rw [dummyWireEq_58 a h]
  rw [dummyWireEq_59 a h]
  rw [dummyWireEq_60 a h]
  rw [dummyWireEq_61 a h]
  rw [dummyWireEq_62 a h]
  rw [dummyWireEq_63 a h]
  rw [dummyWireEq_64 a h]
  rw [dummyWireEq_65 a h]
  rw [dummyWireEq_66 a h]
  rw [dummyWireEq_67 a h]
  rw [dummyWireEq_68 a h]
  rw [dummyWireEq_69 a h]
  rw [dummyWireEq_70 a h]
  rw [dummyWireEq_71 a h]
  rw [dummyWireEq_72 a h]
  rw [dummyWireEq_73 a h]
  rw [dummyWireEq_74 a h]
  rw [dummyWireEq_75 a h]
  rw [dummyWireEq_76 a h]
  rw [dummyWireEq_77 a h]
  rw [dummyWireEq_78 a h]
  rw [dummyWireEq_79 a h]
  rw [dummyWireEq_80 a h]
  rw [dummyWireEq_81 a h]
  rw [dummyWireEq_82 a h]
  rw [dummyWireEq_83 a h]
  rw [dummyWireEq_84 a h]
  rw [dummyWireEq_85 a h]


theorem zeroAsset (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    allDummyF (rows a) * a (.virt 17206) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  rw [← allDummy_eq a h, ← (publicBatchWrapper86_f2665 a h), (publicBatchWrapper86_f2666 a h), kzero]


theorem zeroFee (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    allDummyF (rows a) * a (.virt 17207) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  rw [← allDummy_eq a h, ← (publicBatchWrapper86_f2667 a h), (publicBatchWrapper86_f2668 a h), kzero]


theorem zeroBlock (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    ∀ j, allDummyF (rows a) * blockRef a j = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  intro j; fin_cases j
  · show allDummyF (rows a) * a (.virt 17208) = 0
    rw [← allDummy_eq a h, ← (publicBatchWrapper86_f2669 a h), (publicBatchWrapper86_f2670 a h), kzero]
  · show allDummyF (rows a) * a (.virt 17209) = 0
    rw [← allDummy_eq a h, ← (publicBatchWrapper86_f2671 a h), (publicBatchWrapper86_f2672 a h), kzero]
  · show allDummyF (rows a) * a (.virt 17210) = 0
    rw [← allDummy_eq a h, ← (publicBatchWrapper86_f2673 a h), (publicBatchWrapper86_f2674 a h), kzero]
  · show allDummyF (rows a) * a (.virt 17211) = 0
    rw [← allDummy_eq a h, ← (publicBatchWrapper86_f2675 a h), (publicBatchWrapper86_f2676 a h), kzero]


theorem zeroNumber (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    allDummyF (rows a) * a (.virt 17212) = 0 := by
  obtain ⟨kslots, ktot, kzero, _⟩ := consts a h
  rw [← allDummy_eq a h, ← (publicBatchWrapper86_f2677 a h), (publicBatchWrapper86_f2678 a h), kzero]

end Plonky2Bridge.PublicWrapper86
