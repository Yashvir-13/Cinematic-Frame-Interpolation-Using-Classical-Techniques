import cv2
import numpy as np
from typing import Tuple
from .base import BaseInterpolator

class FarnebackInterpolator(BaseInterpolator):
    """
    Gunnar Farneback Optical Flow Interpolator.
    """
    
    def __init__(self, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0):
        self.pyr_scale = pyr_scale
        self.levels = levels
        self.winsize = winsize
        self.iterations = iterations
        self.poly_n = poly_n
        self.poly_sigma = poly_sigma
        self.flags = flags

    def compute_bidirectional_flow(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes bidirectional optical flow using Farneback.
        """
        if img1.ndim == 3:
            prev_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = img1
            
        if img2.ndim == 3:
            curr_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = img2
            
        flow12 = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 
                                              self.pyr_scale, self.levels, self.winsize, 
                                              self.iterations, self.poly_n, self.poly_sigma, self.flags)
        
        flow21 = cv2.calcOpticalFlowFarneback(curr_gray, prev_gray, None, 
                                              self.pyr_scale, self.levels, self.winsize, 
                                              self.iterations, self.poly_n, self.poly_sigma, self.flags)
        
        return flow12, flow21
