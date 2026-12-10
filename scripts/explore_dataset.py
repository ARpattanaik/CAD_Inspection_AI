from __future__ import annotations
import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_loader import discover_dataset, load_image, mask_labels
from src.mask_processor import extract_regions

def main() -> None:
    p=argparse.ArgumentParser(); p.add_argument('--data',default='AI_sample_CAD'); p.add_argument('--output',default='outputs'); a=p.parse_args()
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True); samples=discover_dataset(a.data)
    lines=['# Dataset analysis','','## Discovery',f'- Valid assembly groups: {len(samples)}','- Naming observed: `FG_00.png` is synthetic CAD; `BG_00*.png` is photography. This is a dataset-specific adaptation of the requested Real/CAD naming.','- Mask encoding: 3-channel BGR bitmap; B/G are zero and the red channel stores 8-bit `StencilValue` labels. Nearest-neighbour warp is mandatory.','']
    for s in samples:
        cad=load_image(s.cad_path); mask=load_image(s.mask_path,cv2.IMREAD_UNCHANGED); labels=mask_labels(mask); regions=extract_regions(labels,s.components)
        lines += [f'## {s.identifier}',f'- CAD: {s.cad_path.name}, {cad.shape[1]}×{cad.shape[0]} BGR; real files: '+', '.join(x.name for x in s.real_paths),f'- Mask: {mask.shape}, `{mask.dtype}`, labels present: {np.unique(labels).tolist()}',f'- Mapped components: {len(s.components)}; visible mask components: {sum(r.area>0 for r in regions)}; zero-pixel mappings: {sum(r.area==0 for r in regions)}','- Visual observation: CAD has a black synthetic background; real images have uncontrolled backgrounds and lighting. Root sample is a similar oblique/front view; TestCase2 real photo is rear/side while CAD is front, so global 2D registration is not trustworthy for presence/absence.','', '### Component mask areas','| ID | Component | Stencil | Area px | BBox |','|---:|---|---:|---:|---|']
        for r in regions: lines.append(f'| {r.spec.component_id} | {r.spec.name} | {r.spec.stencil_value} | {r.area} | {r.bbox or "not visible"} |')
        # Color label preview and contact panel.
        color=cv2.applyColorMap(cv2.normalize(labels,None,0,255,cv2.NORM_MINMAX).astype(np.uint8),cv2.COLORMAP_TURBO)
        vis=cad.copy()
        for r in regions:
            if r.bbox: cv2.rectangle(vis,(r.bbox[0],r.bbox[1]),(r.bbox[0]+r.bbox[2],r.bbox[1]+r.bbox[3]),(0,255,255),2)
        real=load_image(s.real_paths[0]); thumbs=[cv2.resize(x,(600,450),interpolation=cv2.INTER_AREA) for x in (cad,color,vis,real)]
        grid=np.vstack([np.hstack(thumbs[:2]),np.hstack(thumbs[2:])]); cv2.imwrite(str(out/f'{s.identifier.replace("/","_")}_dataset_overview.png'),grid)
    (out/'dataset_analysis.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'Wrote {out}/dataset_analysis.md for {len(samples)} groups')
if __name__=='__main__': main()
