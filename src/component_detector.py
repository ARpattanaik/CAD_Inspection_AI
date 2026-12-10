from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import cv2
import numpy as np

from .mask_processor import ComponentRegion
from .preprocessing import edges


@dataclass
class ComponentResult:
    component_id: int
    name: str
    status: str
    matching_confidence: float
    expected_bbox: tuple[int, int, int, int] | None
    detected_bbox: tuple[int, int, int, int] | None
    visible_area: int
    metrics: dict[str, float]
    reason: str
    processing_ms: float


def _bbox(binary: np.ndarray):
    pts = cv2.findNonZero(binary)
    return tuple(map(int, cv2.boundingRect(pts))) if pts is not None else None


def detect_components(regions: list[ComponentRegion], projected_labels: np.ndarray | None, real: np.ndarray, reliable: bool, present_threshold: float=.40, absent_threshold: float=.16, min_area: int=80, anchor_scores: dict[int, float] | None=None, anchor_present_threshold: float=.30, anchor_absent_threshold: float=.22) -> list[ComponentResult]:
    real_edges = edges(real)
    anchor_scores = anchor_scores or {}
    out: list[ComponentResult] = []
    for region in regions:
        begun = perf_counter()
        if region.area == 0:
            out.append(ComponentResult(region.spec.component_id, region.spec.name, "UNCERTAIN", 0., None, None, 0, {}, "No visible pixels for this mapped component in supplied CAD mask", (perf_counter()-begun)*1000)); continue
        if not reliable or projected_labels is None:
            out.append(ComponentResult(region.spec.component_id, region.spec.name, "UNCERTAIN", 0., region.bbox, None, 0, {}, "Global CAD-to-real registration is not reliable; absence is not inferred", (perf_counter()-begun)*1000)); continue
        projected = (projected_labels == region.spec.stencil_value).astype(np.uint8) * 255
        area = int(np.count_nonzero(projected)); bbox = _bbox(projected)
        if area < min_area or bbox is None:
            out.append(ComponentResult(region.spec.component_id, region.spec.name, "UNCERTAIN", 0., bbox, None, area, {}, "Projected region is too small or outside the camera frame", (perf_counter()-begun)*1000)); continue
        # Edge support measures independently observed structure close to expected component boundary.
        boundary = cv2.morphologyEx(projected, cv2.MORPH_GRADIENT, np.ones((3,3), np.uint8))
        support_zone = cv2.dilate(boundary, np.ones((9,9), np.uint8))
        support = float(np.count_nonzero((real_edges > 0) & (support_zone > 0)) / max(np.count_nonzero(support_zone), 1))
        interior_edges = float(np.count_nonzero((real_edges > 0) & (projected > 0)) / max(area, 1))
        confidence = float(np.clip((0.75 * support + 0.25 * interior_edges) / 0.20, 0, 1))
        # Compact fasteners may have a directly observed CAD-template response
        # from bounded registration search. This is stronger evidence than a
        # generic edge-density score across a CAD-to-photo appearance gap.
        template_score = anchor_scores.get(region.spec.stencil_value)
        if template_score is not None and template_score >= anchor_present_threshold:
            confidence = float(template_score); status = "PRESENT"
            reason = f"Compact-component template similarity {template_score:.3f} passed the bounded local-match threshold; projected edge support was {support:.3f}."
        elif template_score is not None and template_score <= anchor_absent_threshold:
            confidence = float(template_score); status = "ABSENT"
            reason = f"Compact-component template similarity {template_score:.3f} was below the local-match absence threshold after validated registration."
        elif confidence >= present_threshold:
            status = "PRESENT"; reason = f"Observed edge support {support:.3f} around the projected boundary and interior texture support {interior_edges:.3f}."
        else:
            status = "UNCERTAIN"; reason = f"Edge evidence (boundary {support:.3f}, interior {interior_edges:.3f}) is insufficient alone to make a component-level presence/absence claim."
        metrics = {"boundary_edge_support": support, "interior_edge_density": interior_edges}
        if template_score is not None: metrics["local_template_similarity"] = float(template_score)
        out.append(ComponentResult(region.spec.component_id, region.spec.name, status, confidence, bbox, bbox if status=="PRESENT" else None, area, metrics, reason, (perf_counter()-begun)*1000))
    return out
