"""Per-component visual cards generated from actual CAD, reference, and test pixels."""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .inspection_engine import InspectionResult

def _font(size:int):
    for path in ('/System/Library/Fonts/Supplemental/Arial.ttf','/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'):
        try:return ImageFont.truetype(path,size)
        except OSError:pass
    return ImageFont.load_default()

def save_evidence(result:InspectionResult, output:Path)->None:
    output.mkdir(parents=True,exist_ok=True)
    for comp in result.components:
        canvas=Image.new('RGB',(1600,590),(16,29,44));draw=ImageDraw.Draw(canvas)
        spec=result.sample.components[comp.component_id]
        mask=np.uint8(result.labels==spec.stencil_value)*255
        coords=cv2.findNonZero(mask)
        cadbox=cv2.boundingRect(coords) if coords is not None else None
        realbox=comp.expected_bbox
        if cadbox:
            x,y,w,h=cadbox
            if w>600 or h>600:
                _,cc,stats,_=cv2.connectedComponentsWithStats((mask>0).astype(np.uint8));j=1+int(np.argmax(stats[1:,4]));x,y,w,h=(int(v) for v in stats[j,:4])
            pcad=(max(0,x-25),max(0,y-25),min(result.cad.shape[1],x+w+25),min(result.cad.shape[0],y+h+25))
        else:pcad=(0,0,1,1)
        if realbox:
            x,y,w,h=realbox;pad=max(35,int(.15*max(w,h)));preal=(max(0,x-pad),max(0,y-pad),min(result.real.shape[1],x+w+pad),min(result.real.shape[0],y+h+pad))
        else:preal=(0,0,1,1)
        crops=[('CAD',result.cad,pcad),('CAD mask',cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR),pcad),('Real reference',result.reference if result.reference is not None else result.real,preal),('Inspected real',result.real,preal)]
        for i,(label,array,box) in enumerate(crops):
            x0,y0,x1,y1=box;tile=Image.fromarray(cv2.cvtColor(array[y0:y1,x0:x1],cv2.COLOR_BGR2RGB));tile.thumbnail((370,290));canvas.paste(tile,(15+i*397+(370-tile.width)//2,100+(290-tile.height)//2));draw.text((17+i*397,68),label,font=_font(21),fill=(215,235,242))
        if result.difference is not None and realbox:
            x0,y0,x1,y1=preal;heat=cv2.applyColorMap(np.uint8(np.clip(result.difference[y0:y1,x0:x1].astype(np.float32)*3,0,255)),cv2.COLORMAP_TURBO)
            tile=Image.fromarray(cv2.cvtColor(heat,cv2.COLOR_BGR2RGB));tile.thumbnail((280,145));canvas.paste(tile,(1250,415));draw.text((1250,390),'Difference heatmap',font=_font(17),fill=(215,235,242))
        draw.text((18,14),f'{comp.component_id:02d} {comp.name}',font=_font(25),fill=(245,250,252))
        draw.text((18,400),f'{comp.status}  |  score {comp.matching_confidence:.3f}  |  {result.inspection_method}',font=_font(21),fill=(75,218,190) if comp.status=='PRESENT' else (245,95,95) if comp.status=='ABSENT' else (240,184,75))
        draw.text((18,443),f'CAD bbox {cadbox}  |  expected real {realbox}  |  detected real {comp.detected_bbox}',font=_font(15),fill=(190,210,219))
        text=comp.reason
        for i in range(0,len(text),115):draw.text((18,473+(i//115)*27),text[i:i+115],font=_font(16),fill=(215,226,232))
        canvas.save(output/f'{comp.component_id:02d}_{spec.stencil_value:02d}.png')
