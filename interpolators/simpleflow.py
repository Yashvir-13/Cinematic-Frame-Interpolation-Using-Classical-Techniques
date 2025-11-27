import cv2
import numpy as np
from typing import Tuple
from .base import BaseInterpolator

class SimpleFlowInterpolator(BaseInterpolator):
    """
    SimpleFlow Interpolator.
    """
    
    def __init__(self, layers=3, averaging_block_size=2, max_flow=4):
        self.layers = layers
        self.averaging_block_size = averaging_block_size
        self.max_flow = max_flow

    def compute_bidirectional_flow(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes bidirectional optical flow using SimpleFlow.
        """
        if img1.ndim == 2:
            img1 = cv2.cvtColor(img1, cv2.COLOR_GRAY2BGR)
        if img2.ndim == 2:
            img2 = cv2.cvtColor(img2, cv2.COLOR_GRAY2BGR)
            
        # calcOpticalFlowSF requires color images usually, or at least 3 channels?
        # Documentation says: "Input images"
        
        flow12 = cv2.optflow.calcOpticalFlowSF(img1, img2, self.layers, self.averaging_block_size, self.max_flow)
        flow21 = cv2.optflow.calcOpticalFlowSF(img2, img1, self.layers, self.averaging_block_size, self.max_flow)
        
        return flow12, flow21
