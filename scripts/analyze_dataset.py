"""Generate lossless mask and image relationship diagnostics from original files."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from PIL import Image, ImageDraw
from src.dataset_loader import discover_dataset, load_image, mask_labels

def main():
    out=Path('outputs/forensics');out.mkdir(parents=True,exist_ok=True)
    lines=['assembly,image,component_id,name,stencil,raw_area,largest_island,raw_bbox,islands_over_25']
    for sample in discover_dataset('AI_sample_CAD'):
        tag=sample.identifier.replace('/','_');cad=Image.open(sample.cad_path).convert('RGB')
        raw=np.asarray(Image.open(sample.mask_path))
        assert raw.ndim==3 and np.all(raw[:,:,1:]==0)
        labels=raw[:,:,0]
        color=cv2.applyColorMap(np.uint8(labels*7),cv2.COLORMAP_TURBO)
        cv2.imwrite(str(out/f'{tag}_color_mask.png'),color)
        Image.fromarray(labels).save(out/f'{tag}_raw_mask.png')
        gallery=Image.new('RGB',(1600,((len(sample.components)+3)//4)*270),(20,30,42));draw=ImageDraw.Draw(gallery)
        maskdir=out/tag;maskdir.mkdir(exist_ok=True)
        for i,spec in enumerate(sample.components):
            m=np.uint8(labels==spec.stencil_value);n,cc,stats,_=cv2.connectedComponentsWithStats(m)
            parts=sorted((int(v) for v in stats[1:,4]),reverse=True);a=int(m.sum())
            box=cv2.boundingRect(cv2.findNonZero(m)) if a else None
            lines.append(f'{sample.identifier},{sample.mask_path.name},{spec.component_id},"{spec.name}",{spec.stencil_value},{a},{parts[0] if parts else 0},"{box}",{sum(v>25 for v in parts)}')
            Image.fromarray(m*255).save(maskdir/f'{spec.component_id:02d}_{spec.stencil_value:02d}.png')
            if box:
                x,y,w,h=box
                if w>350 and parts and parts[0]<1000: # gallery around representative island, not scattered noise
                    j=1+int(np.argmax(stats[1:,4]));x,y,w,h=(int(z) for z in stats[j,:4])
                pad=25;crop=cad.crop((max(0,x-pad),max(0,y-pad),min(cad.width,x+w+pad),min(cad.height,y+h+pad)))
                crop.thumbnail((370,220));gallery.paste(crop,((i%4)*400+15,(i//4)*270+40))
            draw.text(((i%4)*400+12,(i//4)*270+10),f'{spec.component_id:02d} {spec.name[:44]} | {a}px',fill='white')
        gallery.save(out/f'{tag}_component_gallery.jpg',quality=92)
        sheet=Image.new('RGB',(1800,((len(sample.real_paths)+1)//2)*740),(20,30,42));d=ImageDraw.Draw(sheet)
        for i,p in enumerate(sample.real_paths):
            photo=Image.open(p).convert('RGB');photo.thumbnail((850,620));x=(i%2)*900;y=(i//2)*740;sheet.paste(photo,(x,y+80));d.text((x+15,y+20),f'{sample.identifier} / {p.name}',fill='white')
        if len(sample.real_paths)==1:
            c=cad.copy();c.thumbnail((850,620));sheet.paste(c,(900,80));d.text((915,20),f'{sample.identifier} / CAD',fill='white')
        sheet.save(out/f'{tag}_contact_sheet.jpg',quality=92)
        if len(sample.real_paths)>1:
            ref=load_image(sample.real_paths[0]);
            for p in sample.real_paths[1:]:
                diff=cv2.absdiff(ref,load_image(p));gray=diff.max(2);heat=cv2.applyColorMap(np.uint8(np.clip(gray*3,0,255)),cv2.COLORMAP_TURBO)
                cv2.imwrite(str(out/f'{tag}_{p.stem}_difference.png'),heat)
    (out/'component_statistics.csv').write_text('\n'.join(lines)+'\n')
    print(f'Forensics written to {out}')
if __name__=='__main__':main()
