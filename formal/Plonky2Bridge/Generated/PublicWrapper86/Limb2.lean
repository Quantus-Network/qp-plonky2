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

theorem blockLimb_2 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 31) = blockRef (rows a) 2 := by
  obtain ⟨kslots, ktot, kzero, kone⟩ := consts a h
  rw [(publicBatchWrapper86_f1628 a h)]
  rw [(publicBatchWrapper86_f1618 a h)]
  rw [(publicBatchWrapper86_f1608 a h)]
  rw [(publicBatchWrapper86_f1598 a h)]
  rw [(publicBatchWrapper86_f1588 a h)]
  rw [(publicBatchWrapper86_f1578 a h)]
  rw [(publicBatchWrapper86_f1568 a h)]
  rw [(publicBatchWrapper86_f1558 a h)]
  rw [(publicBatchWrapper86_f1548 a h)]
  rw [(publicBatchWrapper86_f1538 a h)]
  rw [(publicBatchWrapper86_f1528 a h)]
  rw [(publicBatchWrapper86_f1518 a h)]
  rw [(publicBatchWrapper86_f1508 a h)]
  rw [(publicBatchWrapper86_f1498 a h)]
  rw [(publicBatchWrapper86_f1488 a h)]
  rw [(publicBatchWrapper86_f1478 a h)]
  rw [(publicBatchWrapper86_f1468 a h)]
  rw [(publicBatchWrapper86_f1458 a h)]
  rw [(publicBatchWrapper86_f1448 a h)]
  rw [(publicBatchWrapper86_f1438 a h)]
  rw [(publicBatchWrapper86_f1428 a h)]
  rw [(publicBatchWrapper86_f1418 a h)]
  rw [(publicBatchWrapper86_f1408 a h)]
  rw [(publicBatchWrapper86_f1398 a h)]
  rw [(publicBatchWrapper86_f1388 a h)]
  rw [(publicBatchWrapper86_f1378 a h)]
  rw [(publicBatchWrapper86_f1368 a h)]
  rw [(publicBatchWrapper86_f1358 a h)]
  rw [(publicBatchWrapper86_f1348 a h)]
  rw [(publicBatchWrapper86_f1338 a h)]
  rw [(publicBatchWrapper86_f1328 a h)]
  rw [(publicBatchWrapper86_f1318 a h)]
  rw [(publicBatchWrapper86_f1308 a h)]
  rw [(publicBatchWrapper86_f1298 a h)]
  rw [(publicBatchWrapper86_f1288 a h)]
  rw [(publicBatchWrapper86_f1278 a h)]
  rw [(publicBatchWrapper86_f1268 a h)]
  rw [(publicBatchWrapper86_f1258 a h)]
  rw [(publicBatchWrapper86_f1248 a h)]
  rw [(publicBatchWrapper86_f1238 a h)]
  rw [(publicBatchWrapper86_f1228 a h)]
  rw [(publicBatchWrapper86_f1218 a h)]
  rw [(publicBatchWrapper86_f1208 a h)]
  rw [(publicBatchWrapper86_f1198 a h)]
  rw [(publicBatchWrapper86_f1188 a h)]
  rw [(publicBatchWrapper86_f1178 a h)]
  rw [(publicBatchWrapper86_f1168 a h)]
  rw [(publicBatchWrapper86_f1158 a h)]
  rw [(publicBatchWrapper86_f1148 a h)]
  rw [(publicBatchWrapper86_f1138 a h)]
  rw [(publicBatchWrapper86_f1128 a h)]
  rw [(publicBatchWrapper86_f1118 a h)]
  rw [(publicBatchWrapper86_f1108 a h)]
  rw [(publicBatchWrapper86_f1098 a h)]
  rw [(publicBatchWrapper86_f1088 a h)]
  rw [(publicBatchWrapper86_f1078 a h)]
  rw [(publicBatchWrapper86_f1068 a h)]
  rw [(publicBatchWrapper86_f1058 a h)]
  rw [(publicBatchWrapper86_f1048 a h)]
  rw [(publicBatchWrapper86_f1038 a h)]
  rw [(publicBatchWrapper86_f1028 a h)]
  rw [(publicBatchWrapper86_f1018 a h)]
  rw [(publicBatchWrapper86_f1008 a h)]
  rw [(publicBatchWrapper86_f998 a h)]
  rw [(publicBatchWrapper86_f988 a h)]
  rw [(publicBatchWrapper86_f978 a h)]
  rw [(publicBatchWrapper86_f968 a h)]
  rw [(publicBatchWrapper86_f958 a h)]
  rw [(publicBatchWrapper86_f948 a h)]
  rw [(publicBatchWrapper86_f938 a h)]
  rw [(publicBatchWrapper86_f928 a h)]
  rw [(publicBatchWrapper86_f918 a h)]
  rw [(publicBatchWrapper86_f908 a h)]
  rw [(publicBatchWrapper86_f898 a h)]
  rw [(publicBatchWrapper86_f888 a h)]
  rw [(publicBatchWrapper86_f878 a h)]
  rw [(publicBatchWrapper86_f868 a h)]
  rw [(publicBatchWrapper86_f858 a h)]
  rw [(publicBatchWrapper86_f848 a h)]
  rw [(publicBatchWrapper86_f838 a h)]
  rw [(publicBatchWrapper86_f828 a h)]
  rw [(publicBatchWrapper86_f818 a h)]
  rw [(publicBatchWrapper86_f808 a h)]
  rw [(publicBatchWrapper86_f798 a h)]
  rw [(publicBatchWrapper86_f788 a h)]
  rw [(publicBatchWrapper86_f778 a h)]
  rw [kzero, selChain_eq a h]
  rw [blockRef, rows, scanRef_86]
  rfl

end Plonky2Bridge.PublicWrapper86
