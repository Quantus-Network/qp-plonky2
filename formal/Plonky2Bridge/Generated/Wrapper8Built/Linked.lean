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
  exact (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_0 linked_496) (BuildCert.links_append linked_993 linked_1489)) (BuildCert.links_append (BuildCert.links_append linked_1986 linked_2482) (BuildCert.links_append linked_2979 linked_3476))) (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_3973 linked_4469) (BuildCert.links_append linked_4966 linked_5462)) (BuildCert.links_append (BuildCert.links_append linked_5959 linked_6455) (BuildCert.links_append linked_6952 linked_7449)))) (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_7946 linked_8442) (BuildCert.links_append linked_8939 linked_9435)) (BuildCert.links_append (BuildCert.links_append linked_9932 linked_10428) (BuildCert.links_append linked_10925 linked_11422))) (BuildCert.links_append (BuildCert.links_append (BuildCert.links_append linked_11919 linked_12415) (BuildCert.links_append linked_12912 linked_13409)) (BuildCert.links_append (BuildCert.links_append linked_13906 linked_14402) (BuildCert.links_append linked_14899 linked_15396)))))

end Plonky2Bridge.Wrapper8
