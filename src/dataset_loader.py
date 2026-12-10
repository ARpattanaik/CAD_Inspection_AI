from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class ComponentSpec:
    component_id: int
    name: str
    stencil_value: int


@dataclass(frozen=True)
class AssemblySample:
    identifier: str
    root: Path
    cad_path: Path
    real_paths: tuple[Path, ...]
    mask_path: Path
    mapping_path: Path
    components: tuple[ComponentSpec, ...]


def _read_mapping(path: Path) -> tuple[ComponentSpec, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not data:
        raise ValueError(f"{path}: expected a non-empty object mapping mask filename to entries")
    entries = next(iter(data.values()))
    if not isinstance(entries, list):
        raise ValueError(f"{path}: mapping entries must be a list")
    out: list[ComponentSpec] = []
    for index, item in enumerate(entries):
        if not isinstance(item, dict) or "Name" not in item or "StencilValue" not in item:
            raise ValueError(f"{path}: entry {index} lacks Name/StencilValue")
        out.append(ComponentSpec(index, str(item["Name"]), int(item["StencilValue"])))
    return tuple(out)


def _infer_images(directory: Path, mask: Path) -> tuple[Path, tuple[Path, ...]]:
    """Infer supplied naming convention: FG is synthetic CAD; BG variants are photos.

    Falls back to filename cues for canonical *_CAD/_Real naming.
    """
    images = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not images:
        raise ValueError(f"{directory}: no raster images")
    cad = next((p for p in images if "_cad" in p.stem.lower()), None)
    cad = cad or next((p for p in images if p.stem.upper().startswith("FG_")), None)
    if cad is None:
        raise ValueError(f"{directory}: cannot identify CAD image")
    real = tuple(p for p in images if p != cad and ("_real" in p.stem.lower() or p.stem.upper().startswith("BG_")))
    if not real:
        raise ValueError(f"{directory}: cannot identify real image")
    return cad, real


def discover_dataset(root: str | Path) -> list[AssemblySample]:
    root = Path(root)
    samples: list[AssemblySample] = []
    for mapping in sorted(root.rglob("*.json")):
        directory = mapping.parent
        masks = sorted(directory.glob("*Mask*.bmp")) + sorted(directory.glob("*Mask*.png"))
        if not masks:
            LOG.warning("Skipping %s: no mask alongside mapping", mapping)
            continue
        try:
            comps = _read_mapping(mapping)
            cad, reals = _infer_images(directory, masks[0])
            # Read only to validate without altering source files.
            if cv2.imread(str(masks[0]), cv2.IMREAD_UNCHANGED) is None:
                raise ValueError("mask unreadable")
            if cv2.imread(str(cad), cv2.IMREAD_COLOR) is None:
                raise ValueError("CAD unreadable")
            relative = directory.relative_to(root).as_posix()
            samples.append(AssemblySample("root" if relative == "." else relative, directory, cad, reals, masks[0], mapping, comps))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            LOG.warning("Skipping invalid assembly %s: %s", directory, exc)
    return samples


def load_image(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f"Unable to load {path}")
    return image


def mask_labels(mask: np.ndarray) -> np.ndarray:
    """Return indexed labels. The supplied masks are BGR with IDs in red channel."""
    if mask.ndim == 2:
        return mask
    if mask.ndim == 3 and mask.shape[2] >= 3:
        # Preserve exact bytes: dataset uses B=G=0 and R=StencilValue.
        return mask[:, :, 2]
    raise ValueError(f"Unsupported mask shape: {mask.shape}")
