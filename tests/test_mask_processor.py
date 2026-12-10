from src.dataset_loader import discover_dataset, load_image, mask_labels
from src.mask_processor import extract_regions
def test_mask_regions_keep_zero_pixel_entries_visible_in_report():
 s=discover_dataset('AI_sample_CAD')[0]; r=extract_regions(mask_labels(load_image(s.mask_path,-1)),s.components)
 assert len(r)==len(s.components) and any(x.area==0 for x in r)
