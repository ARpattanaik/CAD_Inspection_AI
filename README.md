# CADInspect AI

Production-inspired, explainable visual inspection for the VizExperts assignment. It discovers the supplied files, uses their indexed CAD masks as the expected component definition, attempts CAD-to-photo registration, and produces component-level `PRESENT`, `ABSENT`, or `UNCERTAIN` results with evidence.

## What is implemented

- Dataset discovery and validation for conventional `*_Real`, `*_CAD`, `Mask`, mapping names and the supplied `FG_00`/`BG_00` convention.
- Lossless 8-bit indexed mask parsing. The supplied BMP masks are BGR images whose red channel holds `StencilValue`; mapping entries with zero rendered pixels are retained and reported.
- Connected-component mask repair, bounded CAD-to-reference anchor mapping, identity registration for root real photographs, and per-component real-image change and edge-retention evidence.
- Direct TestCase2 geometry checks for structural panels and local metallic-head evidence at CAD-derived mounting positions.
- Streamlit dashboard with overview, inspection, explorer, diagnostics, batch, and geometry-architecture pages.
- HTML/CSV/JSON/image reporting plus submission-ready visual assets.

## Actual dataset observation

Two groups were found, each with 32 mapping entries. The four root photographs are digital edits of one reference photograph with more than 98.7% identical pixels. The rebuilt engine finds 13 reference-visible parts, including the large box, five washers and five fastener heads. TestImage removes the upper-right washer and fastener (11 PRESENT, 2 ABSENT, 19 NOT_VISIBLE). TestImage2 retains a visually altered installed fastener; TestImage3 edits an upper-left head without removing its washer (both 13 PRESENT, 19 NOT_VISIBLE). TestCase2 has two empty upper mounting positions and two installed lower bolts on a visible plate (4 PRESENT, 2 ABSENT, 24 NOT_VISIBLE, 2 UNCERTAIN). These are image-evidence results, not certified physical ground truth; no statistical accuracy claim is made.

## Setup and commands

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/explore_dataset.py --data AI_sample_CAD --output outputs
.venv/bin/python scripts/analyze_dataset.py
.venv/bin/python scripts/inspect_sample.py --data AI_sample_CAD --sample root --output outputs/root_inspection
.venv/bin/python scripts/inspect_sample.py --assembly root --image BG_00_TestImage.png --output outputs/edited_inspection
.venv/bin/python scripts/inspect_sample.py --assembly TestCase2 --image BG_00.png --output outputs/testcase2_inspection
.venv/bin/python scripts/batch_evaluate.py --data AI_sample_CAD --output outputs/batch
.venv/bin/python scripts/generate_submission.py
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app.py
```

`requirements-ai.txt` is optional; no downloaded model, CUDA, or NVIDIA dependency is required. The baseline runs on macOS Apple Silicon CPU. PyTorch/MPS could support a future DINO feature plugin only after measured improvement.

## Method and limitations

The root comparison uses a complete real reference and direct pixel correspondence, then measures component-region changes and edge retention. Direct TestCase2 inspection checks panel boundaries and fastener center highlights. Scores are interpretable heuristics, **not** calibrated probabilities. `NOT_VISIBLE` marks labels lacking coherent visible mask regions; `UNCERTAIN` marks unresolved appearance or alignment. Verified completeness is PRESENT / (PRESENT + ABSENT) among classified visible parts, and inspection coverage reports the classified share of reference-visible parts.

See [dataset analysis](outputs/dataset_analysis.md), [implemented architecture](docs/architecture.md), and [dimensional-verification architecture](docs/dimensional_verification.md). Pixel-space measurements are never represented as millimetres: physical verification requires calibration, scale/depth or multi-view acquisition, and the original 3D CAD geometry.

Detailed [forensics](outputs/dataset_forensics.md), the independent [visual observation manifest](outputs/validation_manifest.md), per-image reports under `outputs/batch/`, and per-part evidence cards under `outputs/component_evidence/` document what each result can support. The direct TestCase2 classifier has one real example and is not statistically calibrated for new camera setups.

## Layout

`src/` contains the loader, mask processing, preprocessing, registration, detector, engine, visualization and report writer. `scripts/` contains reproducible exploration, single/batch inspection and submission generation. `tests/` covers parsing, components, synthetic registration, and rejection behavior. Generated evidence is under `outputs/` and final assets under `submission/`.
