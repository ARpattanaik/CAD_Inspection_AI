from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from .dataset_loader import ComponentSpec


@dataclass
class ComponentRegion:
    spec: ComponentSpec
    mask: np.ndarray
    bbox: tuple[int, int, int, int] | None
    centroid: tuple[float, float] | None
    area: int
    contour: np.ndarray | None
    raw_area: int = 0
    island_count: int = 0
    visibility: str = "NOT_VISIBLE"


def extract_regions(labels: np.ndarray, components: tuple[ComponentSpec, ...]) -> list[ComponentRegion]:
    regions: list[ComponentRegion] = []
    for spec in components:
        raw = (labels == spec.stencil_value).astype(np.uint8)
        raw_area = int(raw.sum())
        count, connected, stats, _ = cv2.connectedComponentsWithStats(raw)
        island_count = max(count - 1, 0)
        binary = np.zeros_like(raw)
        if island_count:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max())
            # Preserve meaningful disconnected islands; remove the single-pixel
            # rendering traces that made washer/nut boxes span the assembly.
            minimum = max(25, int(largest * .015))
            for index in range(1, count):
                if int(stats[index, cv2.CC_STAT_AREA]) >= minimum:
                    binary[connected == index] = 255
        area = int(np.count_nonzero(binary))
        visibility = "REFERENCE_VISIBLE" if area >= 500 and (int(stats[1:,4].max()) if island_count else 0) >= 250 else "NOT_VISIBLE"
        if area:
            x, y, w, h = cv2.boundingRect(binary)
            moments = cv2.moments(binary)
            centroid = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea) if contours else None
            bbox = (int(x), int(y), int(w), int(h))
        else:
            bbox = centroid = contour = None
        regions.append(ComponentRegion(spec, binary, bbox, centroid, area, contour, raw_area, island_count, visibility))
    return regions
