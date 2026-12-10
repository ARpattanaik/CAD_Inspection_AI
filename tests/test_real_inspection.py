from src.dataset_loader import discover_dataset, load_image, mask_labels
from src.mask_processor import extract_regions
from src.inspection_engine import inspect
from src.report_generator import report_dict

def test_scattered_mask_pixels_do_not_inflate_component_bbox():
    sample=discover_dataset('AI_sample_CAD')[0]
    regions=extract_regions(mask_labels(load_image(sample.mask_path,-1)),sample.components)
    washer=next(r for r in regions if r.spec.name=='large_washer_5')
    assert washer.raw_area>washer.area
    assert washer.bbox is not None and washer.bbox[2]<300 and washer.bbox[3]<300
    assert regions[28].visibility=='NOT_VISIBLE'

def test_real_reference_and_edited_images_have_distinct_results():
    sample=discover_dataset('AI_sample_CAD')[0]
    baseline=inspect(sample,sample.real_paths[0])
    edited=inspect(sample,sample.real_paths[1])
    assert sum(x.status=='ABSENT' for x in baseline.components)==0
    absent={x.name for x in edited.components if x.status=='ABSENT'}
    assert absent=={'large_washer_1','hex nut style 1 gradeab_iso-7_BRep_1.021'}
    assert all(x.status=='NOT_VISIBLE' for x in edited.components if x.name in ['small_washer_1','small_washer_2'])
    report=report_dict('root',edited.components,edited.registration,{})
    assert report['summary']['verified_completeness']==11/13
    assert report['summary']['inspection_coverage']==1.0

def test_direct_panel_and_four_mounting_positions():
    sample=discover_dataset('AI_sample_CAD')[1]
    result=inspect(sample)
    statuses={x.name:x.status for x in result.components}
    assert statuses['Box']=='PRESENT' and statuses['Side cover-1']=='PRESENT'
    assert statuses['Bolts_M8_1']==statuses['Bolts_M8_2']=='ABSENT'
    assert statuses['Bolts_M8_3']==statuses['Bolts_M8_4']=='PRESENT'
    assert all(x.detected_bbox is None for x in result.components if x.status=='ABSENT')
