import Plonky2Bridge.Generated.PublicWrapper86.Scan
import Plonky2Bridge.Generated.PublicWrapper86.Take

namespace Plonky2Bridge.PublicWrapper86

open Plonky2Spec (bselect band bnot bor scanStep)
open Plonky2Spec.Wiring
open Plonky2Spec.Generated
open Plonky2Spec.Poseidon2 (St)
open WormholeSpec (Digest Felt PrivateBatchOutput PublicBatchOutput ExitSlot RandomOracle RPublicBatch
  RPrivateBatch RPublicBatch_totalExitSlots)

variable {p : ℕ} [Fact p.Prime]

set_option maxRecDepth 200000
set_option maxHeartbeats 0

theorem blockLimb_3 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 39) = blockRef (rows a) 3 := by
  obtain ⟨kslots, ktot, kzero, kone⟩ := consts a h
  rw [(publicBatchWrapper86_f1629 a h)]
  rw [(publicBatchWrapper86_f1619 a h)]
  rw [(publicBatchWrapper86_f1609 a h)]
  rw [(publicBatchWrapper86_f1599 a h)]
  rw [(publicBatchWrapper86_f1589 a h)]
  rw [(publicBatchWrapper86_f1579 a h)]
  rw [(publicBatchWrapper86_f1569 a h)]
  rw [(publicBatchWrapper86_f1559 a h)]
  rw [(publicBatchWrapper86_f1549 a h)]
  rw [(publicBatchWrapper86_f1539 a h)]
  rw [(publicBatchWrapper86_f1529 a h)]
  rw [(publicBatchWrapper86_f1519 a h)]
  rw [(publicBatchWrapper86_f1509 a h)]
  rw [(publicBatchWrapper86_f1499 a h)]
  rw [(publicBatchWrapper86_f1489 a h)]
  rw [(publicBatchWrapper86_f1479 a h)]
  rw [(publicBatchWrapper86_f1469 a h)]
  rw [(publicBatchWrapper86_f1459 a h)]
  rw [(publicBatchWrapper86_f1449 a h)]
  rw [(publicBatchWrapper86_f1439 a h)]
  rw [(publicBatchWrapper86_f1429 a h)]
  rw [(publicBatchWrapper86_f1419 a h)]
  rw [(publicBatchWrapper86_f1409 a h)]
  rw [(publicBatchWrapper86_f1399 a h)]
  rw [(publicBatchWrapper86_f1389 a h)]
  rw [(publicBatchWrapper86_f1379 a h)]
  rw [(publicBatchWrapper86_f1369 a h)]
  rw [(publicBatchWrapper86_f1359 a h)]
  rw [(publicBatchWrapper86_f1349 a h)]
  rw [(publicBatchWrapper86_f1339 a h)]
  rw [(publicBatchWrapper86_f1329 a h)]
  rw [(publicBatchWrapper86_f1319 a h)]
  rw [(publicBatchWrapper86_f1309 a h)]
  rw [(publicBatchWrapper86_f1299 a h)]
  rw [(publicBatchWrapper86_f1289 a h)]
  rw [(publicBatchWrapper86_f1279 a h)]
  rw [(publicBatchWrapper86_f1269 a h)]
  rw [(publicBatchWrapper86_f1259 a h)]
  rw [(publicBatchWrapper86_f1249 a h)]
  rw [(publicBatchWrapper86_f1239 a h)]
  rw [(publicBatchWrapper86_f1229 a h)]
  rw [(publicBatchWrapper86_f1219 a h)]
  rw [(publicBatchWrapper86_f1209 a h)]
  rw [(publicBatchWrapper86_f1199 a h)]
  rw [(publicBatchWrapper86_f1189 a h)]
  rw [(publicBatchWrapper86_f1179 a h)]
  rw [(publicBatchWrapper86_f1169 a h)]
  rw [(publicBatchWrapper86_f1159 a h)]
  rw [(publicBatchWrapper86_f1149 a h)]
  rw [(publicBatchWrapper86_f1139 a h)]
  rw [(publicBatchWrapper86_f1129 a h)]
  rw [(publicBatchWrapper86_f1119 a h)]
  rw [(publicBatchWrapper86_f1109 a h)]
  rw [(publicBatchWrapper86_f1099 a h)]
  rw [(publicBatchWrapper86_f1089 a h)]
  rw [(publicBatchWrapper86_f1079 a h)]
  rw [(publicBatchWrapper86_f1069 a h)]
  rw [(publicBatchWrapper86_f1059 a h)]
  rw [(publicBatchWrapper86_f1049 a h)]
  rw [(publicBatchWrapper86_f1039 a h)]
  rw [(publicBatchWrapper86_f1029 a h)]
  rw [(publicBatchWrapper86_f1019 a h)]
  rw [(publicBatchWrapper86_f1009 a h)]
  rw [(publicBatchWrapper86_f999 a h)]
  rw [(publicBatchWrapper86_f989 a h)]
  rw [(publicBatchWrapper86_f979 a h)]
  rw [(publicBatchWrapper86_f969 a h)]
  rw [(publicBatchWrapper86_f959 a h)]
  rw [(publicBatchWrapper86_f949 a h)]
  rw [(publicBatchWrapper86_f939 a h)]
  rw [(publicBatchWrapper86_f929 a h)]
  rw [(publicBatchWrapper86_f919 a h)]
  rw [(publicBatchWrapper86_f909 a h)]
  rw [(publicBatchWrapper86_f899 a h)]
  rw [(publicBatchWrapper86_f889 a h)]
  rw [(publicBatchWrapper86_f879 a h)]
  rw [(publicBatchWrapper86_f869 a h)]
  rw [(publicBatchWrapper86_f859 a h)]
  rw [(publicBatchWrapper86_f849 a h)]
  rw [(publicBatchWrapper86_f839 a h)]
  rw [(publicBatchWrapper86_f829 a h)]
  rw [(publicBatchWrapper86_f819 a h)]
  rw [(publicBatchWrapper86_f809 a h)]
  rw [(publicBatchWrapper86_f799 a h)]
  rw [(publicBatchWrapper86_f789 a h)]
  rw [(publicBatchWrapper86_f779 a h)]
  rw [kzero, selChain_eq a h]
  rw [blockRef, rows, scanRef_86]
  rfl

end Plonky2Bridge.PublicWrapper86
