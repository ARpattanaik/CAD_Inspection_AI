import cv2, numpy as np
from src.registration import register_cad_to_real
def test_synthetic_translation_registration():
 base=np.zeros((300,300,3),np.uint8); cv2.putText(base,'CAD',(50,160),cv2.FONT_HERSHEY_SIMPLEX,2,(255,255,255),4); cv2.circle(base,(100,80),20,(100,100,255),-1)
 moving=cv2.warpAffine(base,np.float32([[1,0,18],[0,1,13]]),(300,300)); r=register_cad_to_real(base,moving)
 assert r.reliable and r.matrix is not None

def test_supplied_root_uses_mask_anchor_fallback():
 from src.dataset_loader import discover_dataset, load_image, mask_labels
 sample=discover_dataset('AI_sample_CAD')[0]
 result=register_cad_to_real(load_image(sample.cad_path),load_image(sample.real_paths[0]),reference_labels=mask_labels(load_image(sample.mask_path,-1)))
 assert result.reliable
 assert result.method == 'CAD-mask anchor templates + affine RANSAC'
 assert len(result.anchor_scores) >= 5
