import cv2
import numpy as np
from typing import Tuple
from .base import BaseInterpolator

class DeepFlowInterpolator(BaseInterpolator):
    """
    DeepFlow Interpolator.
    """
    
    def __init__(self):
        pass

    def compute_bidirectional_flow(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes bidirectional optical flow using DeepFlow.
        """
        # Create the optical flow object here to ensure thread safety
        deepflow = cv2.optflow.createOptFlow_DeepFlow()
        
        if img1.ndim == 3:
            prev_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = img1
            
        if img2.ndim == 3:
            curr_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = img2
            
        flow12 = deepflow.calc(prev_gray, curr_gray, None)
        flow21 = deepflow.calc(curr_gray, prev_gray, None)
        
        return flow12, flow21
