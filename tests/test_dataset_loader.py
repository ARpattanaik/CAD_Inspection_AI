from src.dataset_loader import discover_dataset, load_image, mask_labels
def test_discovers_supplied_groups():
 samples=discover_dataset('AI_sample_CAD'); assert len(samples)==2
 assert all(s.components and s.real_paths for s in samples)
def test_mask_is_indexed_red_channel():
 s=discover_dataset('AI_sample_CAD')[0]; assert mask_labels(load_image(s.mask_path,-1)).ndim==2
