import numpy as np
from src.component_detector import detect_components
from src.dataset_loader import ComponentSpec
from src.mask_processor import ComponentRegion
def test_unsupported_registration_is_uncertain():
 region=ComponentRegion(ComponentSpec(0,'part',1),np.ones((20,20),np.uint8)*255,(0,0,20,20),(10,10),400,None)
 res=detect_components([region],None,np.zeros((30,30,3),np.uint8),False)
 assert res[0].status=='UNCERTAIN'
