# CADInspect AI architecture

```mermaid
flowchart LR
  A[Dataset validation] --> B[Exact mask decoding + connected islands]
  B --> C{Same-view complete real reference?}
  C -->|yes| D[CAD-to-reference mapping]
  D --> E[Real reference/test identity check]
  E --> F[Component difference + edge retention]
  C -->|no| G[Panel edge and fastener crop analysis]
  F --> H[Four-state component result]
  G --> H
  H --> I[Evidence cards + reports + dashboard]
```

The implemented engine uses exact red-channel mask values and filters isolated renderer traces by connected-component size. The root photographs are pixel-aligned digital edits, so CAD masks are transferred to the real reference once; independent real-reference to real-test change and edge-retention measurements determine component status. TestCase2 uses a direct panel geometry check and local bright-metal evidence at four CAD-derived mounting positions. Scores are heuristic evidence measures, not calibrated probabilities.

CAD-to-reference mapping uses bounded compact-fastener anchors with affine RANSAC after feature matching fails; it is validated only for the near-identical root view. Direct TestCase2 inspection uses native mask coordinates on its shared canvas and checks panel sides before assigning panel status. A single projective warp cannot align arbitrary 3D assemblies across large camera changes. The real photographs alone cannot certify hidden components.


## Actual runs

`BG_00_TestImage.png` is an identity-aligned digital edit with 2 evidence-supported ABSENT components: large_washer_1, hex nut style 1 gradeab_iso-7_BRep_1.021. The mask decoder preserves exact red-channel stencil IDs. Connected-component filtering removes scattered renderer traces before registration and reporting. Direct TestCase2 inspection analyzes aligned structural panel edges and metallic highlights at four CAD-derived mounting positions. All reports and evidence cards are under `outputs/batch/` and `outputs/component_evidence/`.
