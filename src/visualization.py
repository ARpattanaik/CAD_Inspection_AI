from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from .component_detector import ComponentResult
from .registration import RegistrationResult

COLORS = {"PRESENT": (50, 205, 50), "ABSENT": (45, 45, 235), "UNCERTAIN": (0, 185, 245), "NOT_VISIBLE": (140, 145, 150)} # BGR


def _fit_label(canvas: np.ndarray, label: str, x: int, y: int, color: tuple[int, int, int]) -> None:
    cv2.putText(canvas, label[:34], (max(3, x), max(16, y)), cv2.FONT_HERSHEY_SIMPLEX, .38, (8, 16, 25), 2, cv2.LINE_AA)
    cv2.putText(canvas, label[:34], (max(3, x), max(16, y)), cv2.FONT_HERSHEY_SIMPLEX, .38, color, 1, cv2.LINE_AA)


def annotate(image: np.ndarray, results: list[ComponentResult], labels: np.ndarray | None, alpha: float=.40) -> np.ndarray:
    out = image.copy()
    for r in results:
        if r.expected_bbox is None or r.status=='NOT_VISIBLE': continue
        color = COLORS[r.status]; x, y, w, h = r.expected_bbox
        # Contours leave the physical surface visible. Very large structural
        # masks are outlined only at their boundary, never filled.
        if labels is not None:
            m=np.uint8(labels==r.component_id+1)*255
            if cv2.countNonZero(m):
                contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                for contour in contours:
                    if cv2.contourArea(contour)>=max(70,.005*r.visible_area):cv2.drawContours(out,[contour],-1,color,2)
        if r.status == "ABSENT":
            for xx in range(x,x+w,18):cv2.line(out,(xx,y),(min(xx+9,x+w),y),color,3)
            for xx in range(x,x+w,18):cv2.line(out,(xx,y+h),(min(xx+9,x+w),y+h),color,3)
            for yy in range(y,y+h,18):cv2.line(out,(x,yy),(x,min(yy+9,y+h)),color,3);cv2.line(out,(x+w,yy),(x+w,min(yy+9,y+h)),color,3)
        elif r.detected_bbox is not None and w*h<200_000:
            dx,dy,dw,dh=r.detected_bbox;cv2.rectangle(out,(dx,dy),(dx+dw,dy+dh),color,1)
        if r.status=='ABSENT':
            label=f'{r.name[:24]} MISSING';cv2.rectangle(out,(x,max(0,y-27)),(min(out.shape[1]-1,x+max(180,10*len(label))),max(0,y-2)),(12,22,32),-1)
            cv2.putText(out,label,(x,max(18,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
    return out


def overlay(cad_warped: np.ndarray, real: np.ndarray) -> np.ndarray:
    return cv2.addWeighted(cad_warped, .45, real, .55, 0)


def save_dashboard(path: Path, identifier: str, cad: np.ndarray, real_annotated: np.ndarray, cad_annotated: np.ndarray, results: list[ComponentResult], registration: RegistrationResult) -> None:
    """Presentation-quality fixed-width dashboard, all values taken from measured results."""
    width, height = 2200, 1500
    sheet = np.full((height,width,3), (20,29,42), dtype=np.uint8)
    cv2.putText(sheet, "CADInspect AI  |  Assembly Inspection", (60,85), cv2.FONT_HERSHEY_SIMPLEX, 1.55, (239,248,255), 3, cv2.LINE_AA)
    cv2.putText(sheet, f"Sample: {identifier}", (62,130), cv2.FONT_HERSHEY_SIMPLEX, .65, (124,212,203), 1, cv2.LINE_AA)
    statuses = {s: sum(r.status==s for r in results) for s in COLORS}
    total=max(1,len(results)); complete=100*statuses['PRESENT']/total
    visible=len(results)-statuses['NOT_VISIBLE'];verified=statuses['PRESENT']+statuses['ABSENT'];coverage=100*verified/max(visible,1); completeness=f'{100*statuses["PRESENT"]/verified:.1f}%' if verified else 'N/A'
    text=f"Expected {len(results)}   Visible {visible}   Present {statuses['PRESENT']}   Absent {statuses['ABSENT']}   Not visible {statuses['NOT_VISIBLE']}   Uncertain {statuses['UNCERTAIN']}"
    cv2.putText(sheet, text, (60,180), cv2.FONT_HERSHEY_SIMPLEX, .65, (230,235,240), 1, cv2.LINE_AA)
    cv2.putText(sheet,f'Coverage {coverage:.1f}%   Verified completeness {completeness}',(60,205),cv2.FONT_HERSHEY_SIMPLEX,.50,(100,215,205),1,cv2.LINE_AA)
    reg=f"Registration: {registration.method}; matches={registration.match_count}; inliers={registration.inlier_count} ({registration.inlier_ratio:.1%}); reprojection error={registration.reprojection_error if registration.reprojection_error is not None else 'n/a'} px; reliable={registration.reliable}"
    cv2.putText(sheet, reg[:190], (60,222), cv2.FONT_HERSHEY_SIMPLEX, .48, (160,176,190), 1, cv2.LINE_AA)
    def panel(image, x, title):
        target=cv2.resize(image,(1000,750),interpolation=cv2.INTER_AREA)
        sheet[285:1035,x:x+1000]=target
        cv2.rectangle(sheet,(x,285),(x+1000,1035),(52,73,93),2)
        cv2.putText(sheet,title,(x,270),cv2.FONT_HERSHEY_SIMPLEX,.70,(239,248,255),2,cv2.LINE_AA)
    panel(cad_annotated,60,"CAD reference / mapped components")
    panel(real_annotated,1140,"Real image / evidence-guided projected regions")
    cv2.putText(sheet,"Component status (heuristic matching confidence, not probability)",(60,1095),cv2.FONT_HERSHEY_SIMPLEX,.7,(239,248,255),2,cv2.LINE_AA)
    y=1140
    for r in results[:14]:
        color=COLORS[r.status]
        line=f"{r.name[:42]:42s}  {r.status:9s}  {r.matching_confidence:.3f}  {r.reason[:85]}"
        cv2.putText(sheet,line,(75,y),cv2.FONT_HERSHEY_SIMPLEX,.43,color,1,cv2.LINE_AA); y+=25
    cv2.imwrite(str(path), sheet)
