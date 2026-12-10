"""Geometry gated direct inspection for panels and exposed fasteners."""
import cv2
import numpy as np
from .component_detector import ComponentResult
from .mask_processor import ComponentRegion

def inspect_direct(real:np.ndarray, regions:list[ComponentRegion])->list[ComponentResult]:
    gray=cv2.cvtColor(real,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(gray,40,100)
    output=[]
    for region in regions:
        spec=region.spec;name=spec.name.lower();box=region.bbox
        if region.visibility=='NOT_VISIBLE':
            output.append(ComponentResult(spec.component_id,spec.name,'NOT_VISIBLE',0.,None,None,0,{'raw_mask_area':float(region.raw_area)},'CAD mask has no coherent visible region for this view.',0.));continue
        if box is None:
            output.append(ComponentResult(spec.component_id,spec.name,'NOT_VISIBLE',0.,None,None,0,{},'No visible CAD mask pixels.',0.));continue
        x,y,w,h=box
        if y+h>=gray.shape[0] or x+w>=gray.shape[1]:
            output.append(ComponentResult(spec.component_id,spec.name,'UNCERTAIN',0.,box,None,0,{},'CAD panel lies outside photo frame.',0.));continue
        if (name.startswith('side cover') or name=='box') and w>700 and h>500:
            margin=max(8,int(.02*min(w,h)))
            sides=[edges[max(0,y-margin):y+margin,x+int(.1*w):x+int(.9*w)],edges[y+h-margin:y+h+margin,x+int(.1*w):x+int(.9*w)],edges[y+int(.1*h):y+int(.9*h),max(0,x-margin):x+margin],edges[y+int(.1*h):y+int(.9*h),x+w-margin:x+w+margin]]
            supports=[min(1.,float(np.count_nonzero(q)/max(q.shape))) for q in sides]
            valid=sum(q>.22 for q in supports)
            status='PRESENT' if valid>=2 else 'UNCERTAIN'
            reason=f'{valid}/4 CAD panel sides have independently observed straight-edge support; per-side scores {supports}.'
            output.append(ComponentResult(spec.component_id,spec.name,status,float(valid/4),box,None,region.area,{'panel_side_support':float(valid),'top_edge_support':supports[0],'bottom_edge_support':supports[1],'left_edge_support':supports[2],'right_edge_support':supports[3]},reason,0.));continue
        if name.startswith('bolts_') and w>90 and h>90 and region.centroid:
            cx,cy=(int(z) for z in region.centroid);radius=max(15,int(.30*min(w,h)))
            crop=gray[cy-radius:cy+radius+1,cx-radius:cx+radius+1]
            ygrid,xgrid=np.ogrid[-radius:radius+1,-radius:radius+1];values=crop[xgrid*xgrid+ygrid*ygrid<radius*radius]
            if values.size<100:
                output.append(ComponentResult(spec.component_id,spec.name,'UNCERTAIN',0.,box,None,0,{},'Fastener ROI has insufficient visible pixels.',0.));continue
            bright=float((values>120).mean());texture=float(values.std())
            center_edges=float((cv2.Canny(crop,50,150)>0).mean())
            # A protruding reflective head has localized highlights; an empty
            # recessed mounting hole lacks them. Both may have circular rims.
            if bright>.025 and texture>10:
                status='PRESENT';reason=f'Central crop has {bright:.1%} bright metallic pixels and {texture:.1f} gray-level deviation, consistent with a protruding head.'
            elif bright<.012:
                status='ABSENT';reason=f'Central crop has only {bright:.1%} bright metallic pixels; dark recessed mounting region replaces the expected head.'
            else:
                status='UNCERTAIN';reason=f'Fastener crop is ambiguous: bright fraction {bright:.1%}, texture {texture:.1f}.'
            score=float(np.clip(bright/.07,0,1))
            detected=None
            if status=='PRESENT':
                bright_map=np.uint8(crop>120)
                points=cv2.findNonZero(bright_map)
                if points is not None:
                    dx,dy,dw,dh=cv2.boundingRect(points)
                    detected=(cx-radius+dx,cy-radius+dy,dw,dh)
            output.append(ComponentResult(spec.component_id,spec.name,status,score,box,detected,region.area,{'metallic_bright_fraction':bright,'center_intensity_std':texture,'center_edge_density':center_edges},reason,0.));continue
        output.append(ComponentResult(spec.component_id,spec.name,'UNCERTAIN',0.,box,None,region.area,{},'No validated real reference or component-specific direct-view evidence for this region.',0.))
    return output
