import cv2
import numpy as np
from typing import Tuple
from .base import BaseInterpolator

class TVL1Interpolator(BaseInterpolator):
    """
    Dual TV-L1 Optical Flow Interpolator.
    """
    
    def __init__(self):
        pass

    def compute_bidirectional_flow(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes bidirectional optical flow using Dual TV-L1.
        """
        # Create the optical flow object here to ensure thread safety
        tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()
        
        # TV-L1 requires grayscale images
        if img1.ndim == 3:
            prev_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = img1
            
        if img2.ndim == 3:
            curr_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = img2
            
        # Compute flow 1 -> 2
        flow12 = tvl1.calc(prev_gray, curr_gray, None)
        
        # Compute flow 2 -> 1
        flow21 = tvl1.calc(curr_gray, prev_gray, None)
        
        return flow12, flow21
