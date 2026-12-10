from __future__ import annotations
import shutil
from pathlib import Path
import sys
import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset_loader import discover_dataset
from src.inspection_engine import export, inspect
from src.visualization import annotate

def architecture_png(path: Path) -> None:
    canvas=np.full((900,1800,3),(44,29,17),np.uint8)
    cv2.putText(canvas,'CADInspect AI - System Architecture',(60,85),cv2.FONT_HERSHEY_SIMPLEX,1.45,(250,248,237),3,cv2.LINE_AA)
    names=['Dataset + mapping\nvalidation','Clean component\nmasks','Real reference or\npanel geometry','Component visual\nevidence','Status + reports']
    for i,name in enumerate(names):
        x=50+i*350; cv2.rectangle(canvas,(x,260),(x+280,470),(77,54,28),-1);cv2.rectangle(canvas,(x,260),(x+280,470),(199,212,101),3)
        for j,line in enumerate(name.split('\n')):cv2.putText(canvas,line,(x+18,345+j*42),cv2.FONT_HERSHEY_SIMPLEX,.65,(237,246,241),2,cv2.LINE_AA)
        if i<4:cv2.arrowedLine(canvas,(x+280,365),(x+340,365),(199,212,101),3,tipLength=.18)
    cv2.putText(canvas,'Safety rule: registration failure or incompatible viewpoint produces UNCERTAIN; absence is not inferred.',(60,620),cv2.FONT_HERSHEY_SIMPLEX,.70,(237,246,241),2,cv2.LINE_AA)
    cv2.putText(canvas,'Future geometry: calibrated RGB/stereo/RGB-D + 3D CAD + PnP/ICP + tolerance checks for true millimetre verification.',(60,690),cv2.FONT_HERSHEY_SIMPLEX,.57,(190,210,215),1,cv2.LINE_AA)
    cv2.imwrite(str(path),canvas)

def geometry_architecture_png(path:Path)->None:
    image=Image.new('RGB',(2200,1040),(16,29,44));draw=ImageDraw.Draw(image)
    try:font=lambda n:ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',n)
    except OSError:font=lambda n:ImageFont.load_default()
    draw.text((65,55),'Future 3D position and dimension verification',font=font(52),fill='white')
    steps=['Industrial RGB / stereo / RGB-D acquisition','Camera intrinsic + extrinsic calibration','3D CAD geometry + nominal tolerances','2D / 3D correspondence; PnP pose','Depth point cloud + ICP where appropriate','6-DoF pose and physical XYZ / angle / size','Tolerance evaluation + quality report']
    for i,label in enumerate(steps):
        x=80+(i%2)*1070;y=165+(i//2)*210
        draw.rounded_rectangle((x,y,x+980,y+155),radius=18,fill=(27,58,76),outline=(100,210,200),width=3)
        draw.text((x+28,y+54),label,font=font(27),fill=(238,247,251))
    draw.text((75,995),'Millimetre dimensions require calibration, known scale, and sufficient depth or multiple views.',font=font(24),fill=(189,214,221))
    image.save(path)

def table_image(path: Path, results) -> None:
    h=max(720,150+34*len(results)); image=np.full((h,1800,3),(42,29,18),np.uint8)
    cv2.putText(image,'Component Analysis - measured inspection evidence',(45,65),cv2.FONT_HERSHEY_SIMPLEX,1,(242,247,250),2,cv2.LINE_AA)
    cv2.putText(image,'Component',(50,120),cv2.FONT_HERSHEY_SIMPLEX,.55,(170,222,213),1);cv2.putText(image,'Status',(720,120),cv2.FONT_HERSHEY_SIMPLEX,.55,(170,222,213),1);cv2.putText(image,'Score',(930,120),cv2.FONT_HERSHEY_SIMPLEX,.55,(170,222,213),1);cv2.putText(image,'Evidence',(1080,120),cv2.FONT_HERSHEY_SIMPLEX,.55,(170,222,213),1)
    colors={'PRESENT':(50,205,50),'ABSENT':(45,45,235),'UNCERTAIN':(0,185,245),'NOT_VISIBLE':(145,145,145)}
    for i,r in enumerate(results):
        y=160+i*34;color=colors[r.status]
        cv2.putText(image,r.name[:62],(50,y),cv2.FONT_HERSHEY_SIMPLEX,.44,(238,242,245),1,cv2.LINE_AA);cv2.putText(image,r.status,(720,y),cv2.FONT_HERSHEY_SIMPLEX,.44,color,1,cv2.LINE_AA);cv2.putText(image,f'{r.matching_confidence:.3f}',(930,y),cv2.FONT_HERSHEY_SIMPLEX,.44,(238,242,245),1,cv2.LINE_AA);cv2.putText(image,r.reason[:80],(1080,y),cv2.FONT_HERSHEY_SIMPLEX,.34,(205,216,222),1,cv2.LINE_AA)
    cv2.imwrite(str(path),image)

def main() -> None:
    cfg=yaml.safe_load(Path('config.yaml').read_text()); samples=discover_dataset('AI_sample_CAD')
    results=[]
    for sample in samples:
        for photo in sample.real_paths:
            inspected=inspect(sample,photo,cfg['registration']|cfg['detection'])
            folder=Path('outputs/batch')/sample.identifier/photo.stem
            report=export(inspected,folder)
            results.append((inspected,report,folder))
    result,report,staging=next(t for t in results if t[0].sample.identifier=='root' and t[0].real_path.name=='BG_00_TestImage.png')
    testcase,test_report,test_folder=next(t for t in results if t[0].sample.identifier=='TestCase2')
    out=Path('submission');out.mkdir(exist_ok=True)
    shutil.copy2(staging/'comparison_dashboard.png',out/'01_Inspection_Dashboard.png')
    cv2.imwrite(str(out/'02_Present_Components.png'),annotate(result.real,[r for r in result.components if r.status=='PRESENT'],result.projected_labels))
    cv2.imwrite(str(out/'03_Missing_Components.png'),annotate(result.real,[r for r in result.components if r.status=='ABSENT'],result.projected_labels))
    def font(size):
        try:return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',size)
        except OSError:return ImageFont.load_default()
    def canvas(title:str,images:list[tuple[str,Path]],dest:Path):
        width=1800;tilew=850;tileh=620;rows=(len(images)+1)//2
        page=Image.new('RGB',(width,130+rows*700),(16,29,44));draw=ImageDraw.Draw(page)
        draw.text((50,40),title,font=font(42),fill='white')
        for i,(caption,path) in enumerate(images):
            picture=Image.open(path).convert('RGB');picture.thumbnail((tilew,tileh));x=50+(i%2)*880;y=120+(i//2)*700
            page.paste(picture,(x+(tilew-picture.width)//2,y+(tileh-picture.height)//2))
            draw.text((x,y+630),caption,font=font(24),fill=(180,220,216))
        page.save(dest)
    reference_image=Path('AI_sample_CAD/BG_00.png')
    canvas('Reference vs test: BG_00_TestImage.png',[('Complete real reference',reference_image),('Inspected real with missing components',staging/'annotated_real.png')],out/'04_Reference_vs_Test_Comparison.png')
    evidence=Path('outputs/component_evidence/root/BG_00_TestImage')
    cards=[(r.name,evidence/f'{r.component_id:02d}_{result.sample.components[r.component_id].stencil_value:02d}.png') for r in result.components if r.status=='ABSENT']
    gallery=Image.new('RGB',(1700,1450),(16,29,44));gd=ImageDraw.Draw(gallery)
    gd.text((40,35),'Defect evidence: reference, test, mask, difference',font=font(38),fill='white')
    for i,(caption,path) in enumerate(cards):
        card=Image.open(path).convert('RGB');card.thumbnail((1600,590))
        gallery.paste(card,(45,105+i*650));gd.text((55,710+i*650),caption,font=font(22),fill=(180,220,216))
    gallery.save(out/'05_Defect_Evidence_Gallery.png')
    shutil.copy2(test_folder/'comparison_dashboard.png',out/'06_TestCase2_Inspection.png')
    rows=['Assembly / image   PRESENT  ABSENT  NOT_VISIBLE  UNCERTAIN  Coverage']
    for entry,rep,_ in results:
        s=rep['summary'];rows.append(f"{entry.sample.identifier}/{entry.real_path.name}    {s['PRESENT']}    {s['ABSENT']}    {s['NOT_VISIBLE']}    {s['UNCERTAIN']}    {100*s['inspection_coverage']:.1f}%" if s['inspection_coverage'] is not None else 'N/A')
    batch=Image.new('RGB',(2200,900),(16,29,44));draw=ImageDraw.Draw(batch);draw.text((45,50),'CADInspect AI - actual batch results',font=font(45),fill='white')
    for i,line in enumerate(rows):draw.text((50,150+i*90),line,font=font(27),fill=(210,240,235))
    batch.save(out/'07_Batch_Inspection_Results.png')
    table_image(out/'08_Component_Analysis.png',result.components)
    if (staging/'feature_matches.png').exists():shutil.copy2(staging/'feature_matches.png',out/'09_Registration_Diagnostics.png')
    architecture_png(out/'10_System_Architecture.png')
    geometry_architecture_png(out/'11_Dimensional_Verification_Architecture.png')
    shutil.copy2(staging/'inspection_report.csv',out/'Inspection_Report.csv');shutil.copy2(staging/'inspection_report.json',out/'Inspection_Report.json')
    missing = [x for x in result.components if x.status == 'ABSENT']
    Path(out/'Technical_Approach.md').write_text(Path('docs/architecture.md').read_text()+f"\n\n## Actual runs\n\n`BG_00_TestImage.png` is an identity-aligned digital edit with {len(missing)} evidence-supported ABSENT components: {', '.join(x.name for x in missing)}. The mask decoder preserves exact red-channel stencil IDs. Connected-component filtering removes scattered renderer traces before registration and reporting. Direct TestCase2 inspection analyzes aligned structural panel edges and metallic highlights at four CAD-derived mounting positions. All reports and evidence cards are under `outputs/batch/` and `outputs/component_evidence/`.\n",encoding='utf-8')
    Path(out/'Validation_Report.md').write_text('# Visual validation observations\n\nRoot reference: five front fasteners and washers visible. TestImage: upper-right fastener and washer digitally removed. TestImage2: upper-right fastener visually altered but installed. TestImage3: upper-left head edited; washer remains visible. TestCase2: two upper empty mounting positions and two lower installed bolts. These are human visual observations rather than certified physical labels. The algorithm outcomes and measurements are stored separately in `outputs/batch/`. No statistical accuracy claim is made.\n',encoding='utf-8')
    Path(out/'Problem_Statement_2_Architecture.md').write_text(Path('docs/dimensional_verification.md').read_text(),encoding='utf-8')
    print(f'Submission prepared in {out}; inspected {len(results)} actual images; primary missing={len(missing)}')
if __name__=='__main__':main()
