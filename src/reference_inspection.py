"""Evidence from exactly aligned real reference and digitally edited test photos."""
from __future__ import annotations
from dataclasses import dataclass
import cv2
import numpy as np
from .component_detector import ComponentResult
from .mask_processor import ComponentRegion
from .registration import RegistrationResult, register_cad_to_real

@dataclass
class ReferenceAnalysis:
    reference: np.ndarray
    projected_masks: dict[int,np.ndarray]
    difference: np.ndarray
    aligned: bool
    method: str
    registration: RegistrationResult

def inspect_reference(cad: np.ndarray, real: np.ndarray, reference: np.ndarray, labels: np.ndarray, regions: list[ComponentRegion]) -> tuple[list[ComponentResult], ReferenceAnalysis]:
    registration=register_cad_to_real(cad,reference,reference_labels=labels)
    if reference.shape != real.shape:
        return [], ReferenceAnalysis(reference,{},np.empty((0,0),np.uint8),False,'unmatched dimensions',registration)
    diff=cv2.absdiff(reference,real).max(axis=2)
    # Identity is measured using the stable part of the image. This dataset's
    # edited photos preserve the original pixels exactly outside small edits.
    identity_fraction=float((diff==0).mean())
    aligned=identity_fraction>.95
    if not aligned:
        return [], ReferenceAnalysis(reference,{},diff,False,'real images not co-registered',registration)
    edge_ref=cv2.Canny(cv2.cvtColor(reference,cv2.COLOR_BGR2GRAY),50,150)
    edge_test=cv2.Canny(cv2.cvtColor(real,cv2.COLOR_BGR2GRAY),50,150)
    projected={};results=[]
    for region in regions:
        spec=region.spec
        if region.visibility=='NOT_VISIBLE':
            results.append(ComponentResult(spec.component_id,spec.name,'NOT_VISIBLE',0.,None,None,0,{'raw_mask_area':float(region.raw_area),'valid_mask_area':float(region.area)},'Mask has no substantial, coherent visible region for this CAD viewpoint.',0.));continue
        if not registration.reliable or registration.matrix is None:
            results.append(ComponentResult(spec.component_id,spec.name,'UNCERTAIN',0.,region.bbox,None,0,{},'CAD to complete real reference mapping is unreliable.',0.));continue
        pm=cv2.warpPerspective(region.mask,registration.matrix,(real.shape[1],real.shape[0]),flags=cv2.INTER_NEAREST)>0
        projected[spec.component_id]=pm.astype(np.uint8)*255
        visible=int(pm.sum())
        if visible<250:
            results.append(ComponentResult(spec.component_id,spec.name,'NOT_VISIBLE',0.,None,None,visible,{},'Component projects to fewer than 250 visible pixels.',0.));continue
        expected=tuple(int(v) for v in cv2.boundingRect(cv2.findNonZero(pm.astype(np.uint8))))
        # The mask is an expected support region, not an actual detection.
        changed=float((diff[pm]>20).mean())
        ref_edges=float((edge_ref[pm]>0).mean());test_edges=float((edge_test[pm]>0).mean())
        edge_retention=float(test_edges/max(ref_edges,1e-4))
        mean_delta=float(diff[pm].mean())
        score=float(np.clip(1-changed,0,1))
        metrics={'changed_fraction_gt20':changed,'mean_channel_difference':mean_delta,'reference_edge_density':ref_edges,'test_edge_density':test_edges,'edge_retention':edge_retention,'reference_identity_fraction':identity_fraction}
        is_large=visible>100000
        if ref_edges<.004 and visible<10_000:
            status='NOT_VISIBLE';reason='CAD label has pixels, but its mapped real region lacks independently visible reference structure.';score=0.
        elif changed<.04:
            status='PRESENT';reason=f'Real reference and test retain {100*(1-changed):.1f}% of component pixels; reference boundary/texture is unchanged.'
        elif is_large and changed<.06:
            status='PRESENT';reason=f'Large structural surface retains {100*(1-changed):.1f}% of pixels; local fastener edit does not remove the assembly body.'
        elif changed>.45 and ref_edges>.012 and edge_retention<.30:
            status='ABSENT';score=float(np.clip(changed*(1-edge_retention),0,1));reason=f'{100*changed:.1f}% of visible region changed and observed edge density dropped from {ref_edges:.3f} to {test_edges:.3f}.'
        elif 'washer' in spec.name.lower() and changed<.25 and edge_retention>.70:
            status='PRESENT';reason=f'Visible washer ring retains {edge_retention:.2f} of reference edge density despite a nearby local edit.'
        elif 'washer' in spec.name.lower() and changed>.40 and edge_retention>.70:
            status='PRESENT';reason=f'Washer region changed in color, but its ring structure retains {edge_retention:.2f} of reference edge density.'
        elif ('hex nut' in spec.name.lower() or 'bolt' in spec.name.lower()) and changed>.40 and edge_retention>.70 and test_edges>.025:
            status='PRESENT';reason=f'Fastener appearance changed, while localized head structure retains {edge_retention:.2f} of reference edge density.'
        else:
            status='UNCERTAIN';reason=f'{100*changed:.1f}% changed; edge retention {edge_retention:.2f} does not establish component removal.'
        # Independent localization: connected real-image edges inside a small
        # expected ROI. No projected expected rectangle is called a detection.
        detected=None
        if status=='PRESENT' and not is_large:
            x,y,w,h=expected; zone=np.zeros(pm.shape,np.uint8);zone[max(0,y-15):min(zone.shape[0],y+h+15),max(0,x-15):min(zone.shape[1],x+w+15)]=1
            actual=cv2.bitwise_and(edge_test,edge_test,mask=zone)
            if cv2.countNonZero(actual)>=30:
                detected=tuple(int(v) for v in cv2.boundingRect(cv2.findNonZero(actual)))
        results.append(ComponentResult(spec.component_id,spec.name,status,score,expected,detected,visible,metrics,reason,0.))
    return results,ReferenceAnalysis(reference,projected,diff,True,f'identity real-to-real ({identity_fraction:.4%} identical pixels)',registration)
