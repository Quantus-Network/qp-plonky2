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

theorem blockLimb_0 (a : Assignment p) (h : Satisfies (publicBatchWrapper86 p) a) :
    a (.wire 165 15) = blockRef (rows a) 0 := by
  obtain ⟨kslots, ktot, kzero, kone⟩ := consts a h
  rw [(publicBatchWrapper86_f1626 a h)]
  rw [(publicBatchWrapper86_f1616 a h)]
  rw [(publicBatchWrapper86_f1606 a h)]
  rw [(publicBatchWrapper86_f1596 a h)]
  rw [(publicBatchWrapper86_f1586 a h)]
  rw [(publicBatchWrapper86_f1576 a h)]
  rw [(publicBatchWrapper86_f1566 a h)]
  rw [(publicBatchWrapper86_f1556 a h)]
  rw [(publicBatchWrapper86_f1546 a h)]
  rw [(publicBatchWrapper86_f1536 a h)]
  rw [(publicBatchWrapper86_f1526 a h)]
  rw [(publicBatchWrapper86_f1516 a h)]
  rw [(publicBatchWrapper86_f1506 a h)]
  rw [(publicBatchWrapper86_f1496 a h)]
  rw [(publicBatchWrapper86_f1486 a h)]
  rw [(publicBatchWrapper86_f1476 a h)]
  rw [(publicBatchWrapper86_f1466 a h)]
  rw [(publicBatchWrapper86_f1456 a h)]
  rw [(publicBatchWrapper86_f1446 a h)]
  rw [(publicBatchWrapper86_f1436 a h)]
  rw [(publicBatchWrapper86_f1426 a h)]
  rw [(publicBatchWrapper86_f1416 a h)]
  rw [(publicBatchWrapper86_f1406 a h)]
  rw [(publicBatchWrapper86_f1396 a h)]
  rw [(publicBatchWrapper86_f1386 a h)]
  rw [(publicBatchWrapper86_f1376 a h)]
  rw [(publicBatchWrapper86_f1366 a h)]
  rw [(publicBatchWrapper86_f1356 a h)]
  rw [(publicBatchWrapper86_f1346 a h)]
  rw [(publicBatchWrapper86_f1336 a h)]
  rw [(publicBatchWrapper86_f1326 a h)]
  rw [(publicBatchWrapper86_f1316 a h)]
  rw [(publicBatchWrapper86_f1306 a h)]
  rw [(publicBatchWrapper86_f1296 a h)]
  rw [(publicBatchWrapper86_f1286 a h)]
  rw [(publicBatchWrapper86_f1276 a h)]
  rw [(publicBatchWrapper86_f1266 a h)]
  rw [(publicBatchWrapper86_f1256 a h)]
  rw [(publicBatchWrapper86_f1246 a h)]
  rw [(publicBatchWrapper86_f1236 a h)]
  rw [(publicBatchWrapper86_f1226 a h)]
  rw [(publicBatchWrapper86_f1216 a h)]
  rw [(publicBatchWrapper86_f1206 a h)]
  rw [(publicBatchWrapper86_f1196 a h)]
  rw [(publicBatchWrapper86_f1186 a h)]
  rw [(publicBatchWrapper86_f1176 a h)]
  rw [(publicBatchWrapper86_f1166 a h)]
  rw [(publicBatchWrapper86_f1156 a h)]
  rw [(publicBatchWrapper86_f1146 a h)]
  rw [(publicBatchWrapper86_f1136 a h)]
  rw [(publicBatchWrapper86_f1126 a h)]
  rw [(publicBatchWrapper86_f1116 a h)]
  rw [(publicBatchWrapper86_f1106 a h)]
  rw [(publicBatchWrapper86_f1096 a h)]
  rw [(publicBatchWrapper86_f1086 a h)]
  rw [(publicBatchWrapper86_f1076 a h)]
  rw [(publicBatchWrapper86_f1066 a h)]
  rw [(publicBatchWrapper86_f1056 a h)]
  rw [(publicBatchWrapper86_f1046 a h)]
  rw [(publicBatchWrapper86_f1036 a h)]
  rw [(publicBatchWrapper86_f1026 a h)]
  rw [(publicBatchWrapper86_f1016 a h)]
  rw [(publicBatchWrapper86_f1006 a h)]
  rw [(publicBatchWrapper86_f996 a h)]
  rw [(publicBatchWrapper86_f986 a h)]
  rw [(publicBatchWrapper86_f976 a h)]
  rw [(publicBatchWrapper86_f966 a h)]
  rw [(publicBatchWrapper86_f956 a h)]
  rw [(publicBatchWrapper86_f946 a h)]
  rw [(publicBatchWrapper86_f936 a h)]
  rw [(publicBatchWrapper86_f926 a h)]
  rw [(publicBatchWrapper86_f916 a h)]
  rw [(publicBatchWrapper86_f906 a h)]
  rw [(publicBatchWrapper86_f896 a h)]
  rw [(publicBatchWrapper86_f886 a h)]
  rw [(publicBatchWrapper86_f876 a h)]
  rw [(publicBatchWrapper86_f866 a h)]
  rw [(publicBatchWrapper86_f856 a h)]
  rw [(publicBatchWrapper86_f846 a h)]
  rw [(publicBatchWrapper86_f836 a h)]
  rw [(publicBatchWrapper86_f826 a h)]
  rw [(publicBatchWrapper86_f816 a h)]
  rw [(publicBatchWrapper86_f806 a h)]
  rw [(publicBatchWrapper86_f796 a h)]
  rw [(publicBatchWrapper86_f786 a h)]
  rw [(publicBatchWrapper86_f776 a h)]
  rw [kzero, selChain_eq a h]
  rw [blockRef, rows, scanRef_86]
  rfl

end Plonky2Bridge.PublicWrapper86
