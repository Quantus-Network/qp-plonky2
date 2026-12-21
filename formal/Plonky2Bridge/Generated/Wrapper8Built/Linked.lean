/-
  AUTO-GENERATED — do not edit by hand.

  Part of `Plonky2Bridge.Generated.Wrapper8Built`, split out of the generated module
  so each Lean module elaborates in bounded memory.
  Regenerate with:

      cargo run -p qp-plonky2-constraint-exporter --bin export-constraints
-/
import Plonky2Bridge.Trusted
import Plonky2Bridge.Generated.LeafBuilt
import Plonky2Spec.Generated.PrivateBatchWrapper8
import Plonky2Bridge.Generated.Wrapper8Built.Links

namespace Plonky2Bridge.Wrapper8

open Plonky2Spec.Wiring
open Plonky2Spec.Generated

set_option maxRecDepth 200000

set_option maxHeartbeats 0

set_option linter.all false

set_option Elab.async false

variable {p : ℕ}

/-- Every copy of the export is linked in the certificate. -/
theorem copies_linked : ∀ xy ∈ (privateBatchWrapper8 p).copies, buildCert.Links xy.1 xy.2 := by
  rw [copies_eq]
  exact (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_0 linked_507) (BuildCert.links_append linked_1015 linked_1522)) (BuildCert.links_append (BuildCert.links_append linked_2030 linked_2537) (BuildCert.links_append linked_3045 linked_3553))) (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_4061 linked_4568) (BuildCert.links_append linked_5076 linked_5583)) (BuildCert.links_append (BuildCert.links_append linked_6091 linked_6598) (BuildCert.links_append linked_7106 linked_7614)))) (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_8122 linked_8629) (BuildCert.links_append linked_9137 linked_9644)) (BuildCert.links_append (BuildCert.links_append linked_10152 linked_10659) (BuildCert.links_append linked_11167 linked_11675))) (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_12183 linked_12690) (BuildCert.links_append linked_13198 linked_13705)) (BuildCert.links_append (BuildCert.links_append linked_14213 linked_14720) (BuildCert.links_append linked_15228 linked_15736)))))

end Plonky2Bridge.Wrapper8
