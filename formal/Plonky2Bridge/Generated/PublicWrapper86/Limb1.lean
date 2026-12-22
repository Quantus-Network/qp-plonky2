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

theorem blockLimb_1 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 23) = blockRef (rows a) 1 := by
  obtain ⟨kslots, ktot, kzero, kone⟩ := consts a h
  rw [(publicBatchWrapper86_f1627 a h)]
  rw [(publicBatchWrapper86_f1617 a h)]
  rw [(publicBatchWrapper86_f1607 a h)]
  rw [(publicBatchWrapper86_f1597 a h)]
  rw [(publicBatchWrapper86_f1587 a h)]
  rw [(publicBatchWrapper86_f1577 a h)]
  rw [(publicBatchWrapper86_f1567 a h)]
  rw [(publicBatchWrapper86_f1557 a h)]
  rw [(publicBatchWrapper86_f1547 a h)]
  rw [(publicBatchWrapper86_f1537 a h)]
  rw [(publicBatchWrapper86_f1527 a h)]
  rw [(publicBatchWrapper86_f1517 a h)]
  rw [(publicBatchWrapper86_f1507 a h)]
  rw [(publicBatchWrapper86_f1497 a h)]
  rw [(publicBatchWrapper86_f1487 a h)]
  rw [(publicBatchWrapper86_f1477 a h)]
  rw [(publicBatchWrapper86_f1467 a h)]
  rw [(publicBatchWrapper86_f1457 a h)]
  rw [(publicBatchWrapper86_f1447 a h)]
  rw [(publicBatchWrapper86_f1437 a h)]
  rw [(publicBatchWrapper86_f1427 a h)]
  rw [(publicBatchWrapper86_f1417 a h)]
  rw [(publicBatchWrapper86_f1407 a h)]
  rw [(publicBatchWrapper86_f1397 a h)]
  rw [(publicBatchWrapper86_f1387 a h)]
  rw [(publicBatchWrapper86_f1377 a h)]
  rw [(publicBatchWrapper86_f1367 a h)]
  rw [(publicBatchWrapper86_f1357 a h)]
  rw [(publicBatchWrapper86_f1347 a h)]
  rw [(publicBatchWrapper86_f1337 a h)]
  rw [(publicBatchWrapper86_f1327 a h)]
  rw [(publicBatchWrapper86_f1317 a h)]
  rw [(publicBatchWrapper86_f1307 a h)]
  rw [(publicBatchWrapper86_f1297 a h)]
  rw [(publicBatchWrapper86_f1287 a h)]
  rw [(publicBatchWrapper86_f1277 a h)]
  rw [(publicBatchWrapper86_f1267 a h)]
  rw [(publicBatchWrapper86_f1257 a h)]
  rw [(publicBatchWrapper86_f1247 a h)]
  rw [(publicBatchWrapper86_f1237 a h)]
  rw [(publicBatchWrapper86_f1227 a h)]
  rw [(publicBatchWrapper86_f1217 a h)]
  rw [(publicBatchWrapper86_f1207 a h)]
  rw [(publicBatchWrapper86_f1197 a h)]
  rw [(publicBatchWrapper86_f1187 a h)]
  rw [(publicBatchWrapper86_f1177 a h)]
  rw [(publicBatchWrapper86_f1167 a h)]
  rw [(publicBatchWrapper86_f1157 a h)]
  rw [(publicBatchWrapper86_f1147 a h)]
  rw [(publicBatchWrapper86_f1137 a h)]
  rw [(publicBatchWrapper86_f1127 a h)]
  rw [(publicBatchWrapper86_f1117 a h)]
  rw [(publicBatchWrapper86_f1107 a h)]
  rw [(publicBatchWrapper86_f1097 a h)]
  rw [(publicBatchWrapper86_f1087 a h)]
  rw [(publicBatchWrapper86_f1077 a h)]
  rw [(publicBatchWrapper86_f1067 a h)]
  rw [(publicBatchWrapper86_f1057 a h)]
  rw [(publicBatchWrapper86_f1047 a h)]
  rw [(publicBatchWrapper86_f1037 a h)]
  rw [(publicBatchWrapper86_f1027 a h)]
  rw [(publicBatchWrapper86_f1017 a h)]
  rw [(publicBatchWrapper86_f1007 a h)]
  rw [(publicBatchWrapper86_f997 a h)]
  rw [(publicBatchWrapper86_f987 a h)]
  rw [(publicBatchWrapper86_f977 a h)]
  rw [(publicBatchWrapper86_f967 a h)]
  rw [(publicBatchWrapper86_f957 a h)]
  rw [(publicBatchWrapper86_f947 a h)]
  rw [(publicBatchWrapper86_f937 a h)]
  rw [(publicBatchWrapper86_f927 a h)]
  rw [(publicBatchWrapper86_f917 a h)]
  rw [(publicBatchWrapper86_f907 a h)]
  rw [(publicBatchWrapper86_f897 a h)]
  rw [(publicBatchWrapper86_f887 a h)]
  rw [(publicBatchWrapper86_f877 a h)]
  rw [(publicBatchWrapper86_f867 a h)]
  rw [(publicBatchWrapper86_f857 a h)]
  rw [(publicBatchWrapper86_f847 a h)]
  rw [(publicBatchWrapper86_f837 a h)]
  rw [(publicBatchWrapper86_f827 a h)]
  rw [(publicBatchWrapper86_f817 a h)]
  rw [(publicBatchWrapper86_f807 a h)]
  rw [(publicBatchWrapper86_f797 a h)]
  rw [(publicBatchWrapper86_f787 a h)]
  rw [(publicBatchWrapper86_f777 a h)]
  rw [kzero, selChain_eq a h]
  rw [blockRef, rows, scanRef_86]
  rfl

end Plonky2Bridge.PublicWrapper86
