from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import time
import cv2
import numpy as np

from .component_detector import ComponentResult, detect_components
from .dataset_loader import AssemblySample, load_image, mask_labels
from .mask_processor import extract_regions
from .registration import RegistrationResult, register_cad_to_real, warp_mask
from .reference_inspection import inspect_reference
from .direct_inspection import inspect_direct
from .report_generator import report_dict, save_reports
from .visualization import annotate, overlay, save_dashboard

@dataclass
class InspectionResult:
    sample: AssemblySample
    real_path: Path
    cad: np.ndarray
    real: np.ndarray
    labels: np.ndarray
    projected_labels: np.ndarray | None
    registration: RegistrationResult
    components: list[ComponentResult]
    elapsed_s: float
    reference: np.ndarray | None = None
    difference: np.ndarray | None = None
    inspection_method: str = "direct CAD-to-real"

def inspect(sample: AssemblySample, real_path: Path | None=None, config: dict | None=None) -> InspectionResult:
    cfg=config or {}; start=time.perf_counter(); real_path=real_path or sample.real_paths[0]
    cad=load_image(sample.cad_path); real=load_image(real_path); mask=load_image(sample.mask_path,cv2.IMREAD_UNCHANGED); labels=mask_labels(mask)
    regions=extract_regions(labels,sample.components)
    if len(sample.real_paths)>1 and sample.real_paths[0].exists():
        reference=load_image(sample.real_paths[0])
        components,analysis=inspect_reference(cad,real,reference,labels,regions)
        if analysis.aligned:
            projected=np.zeros(real.shape[:2],np.uint8)
            for region in regions:
                mask_projected=analysis.projected_masks.get(region.spec.component_id)
                if mask_projected is not None:projected[mask_projected>0]=region.spec.stencil_value
            return InspectionResult(sample,real_path,cad,real,labels,projected,analysis.registration,components,time.perf_counter()-start,reference,analysis.difference,analysis.method)
    reg=register_cad_to_real(cad,real,int(cfg.get('min_matches',8)),labels)
    projected=warp_mask(labels,reg.matrix,real.shape[:2]) if reg.reliable and reg.matrix is not None else None
    components=inspect_direct(real,regions)
    # Direct geometry uses same-image coordinates only when the CAD mask and
    # photo share the image canvas; otherwise no projected localization is drawn.
    if cad.shape[:2]==real.shape[:2]:projected=labels
    return InspectionResult(sample,real_path,cad,real,labels,projected,reg,components,time.perf_counter()-start)

def export(result: InspectionResult, output: str | Path) -> dict:
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    cad_regions=extract_regions(result.labels,result.sample.components)
    cad_components=[replace(component,expected_bbox=region.bbox,detected_bbox=None,visible_area=region.area) for component,region in zip(result.components,cad_regions)]
    cad_ann=annotate(result.cad,cad_components,result.labels)
    real_ann=annotate(result.real,result.components,result.projected_labels)
    cv2.imwrite(str(output/'annotated_cad.png'),cad_ann); cv2.imwrite(str(output/'annotated_real.png'),real_ann)
    if result.registration.reliable and result.registration.matrix is not None:
        warped=cv2.warpPerspective(result.cad,result.registration.matrix,(result.real.shape[1],result.real.shape[0])); cv2.imwrite(str(output/'registration_overlay.png'),overlay(warped,result.real))
    if result.registration.matches_image is not None: cv2.imwrite(str(output/'feature_matches.png'),result.registration.matches_image)
    save_dashboard(output/'comparison_dashboard.png',f'{result.sample.identifier} / {result.real_path.name}',result.cad,real_ann,cad_ann,result.components,result.registration)
    report=report_dict(result.sample.identifier,result.components,result.registration,{"cad":str(result.sample.cad_path),"real":str(result.real_path),"mask":str(result.sample.mask_path),"mapping":str(result.sample.mapping_path)})
    for row,region in zip(report['components'],cad_regions):
        row['cad_bbox']=region.bbox
        row['expected_real_bbox']=row['expected_bbox']
        row['detected_real_bbox']=row['detected_bbox']
        row['localization_method']=('measured real-image edges' if result.reference is not None else 'measured metallic bright region') if row['detected_bbox'] is not None else None
        row['localization_reliability']=row['matching_confidence'] if row['detected_bbox'] is not None else None
    report['processing_time_seconds']=result.elapsed_s
    report['inspection_method']=result.inspection_method
    save_reports(output,report)
    from .evidence_gallery import save_evidence
    save_evidence(result,Path('outputs/component_evidence')/result.sample.identifier/result.real_path.stem)
    return report
