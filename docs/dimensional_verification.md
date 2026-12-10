# Problem Statement 2: positional and dimensional verification

```mermaid
flowchart TB
  A[Industrial RGB / stereo / RGB-D cameras\ncontrolled lighting] --> B[Intrinsic + extrinsic calibration\nreference coordinate system]
  C[3D CAD: component IDs, poses, nominal dimensions, tolerances] --> D[2D/3D correspondence]
  B --> D
  D --> E[PnP / depth point cloud / ICP where appropriate]
  E --> F[Per-component 6-DoF pose and measurement]
  F --> G[Compare XYZ, angle, L/W/H, surface deviation\nagainst engineering tolerances]
  G --> H[PASS / POSITION ERROR / ORIENTATION ERROR / DIMENSION ERROR / MISSING / UNCERTAIN]
```

Accurate millimetre measurements require camera calibration, known scale, suitable camera geometry, and usually depth or multiple viewpoints. A single uncalibrated RGB image cannot establish reliable 3D dimensions. An optional 2D prototype may report only image-space centroid displacement, bounding-box scale, rotation, and mask overlap; these must never be represented as physical measurements.
