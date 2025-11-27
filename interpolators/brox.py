import cv2
import numpy as np
from typing import Tuple
from .base import BaseInterpolator

class BroxInterpolator(BaseInterpolator):
    """
    Brox Optical Flow Interpolator.
    """
    
    def __init__(self, alpha=0.197, gamma=50.0, scale_factor=0.8, inner_iterations=5, outer_iterations=150, solver_iterations=10):
        self.alpha = alpha
        self.gamma = gamma
        self.scale_factor = scale_factor
        self.inner_iterations = inner_iterations
        self.outer_iterations = outer_iterations
        self.solver_iterations = solver_iterations

    def compute_bidirectional_flow(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes bidirectional optical flow using Brox.
        """
        if img1.ndim == 3:
            prev_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = img1
            
        if img2.ndim == 3:
            curr_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = img2
            
        # Ensure float32 and range [0, 1] as Brox usually expects
        prev_gray_f = prev_gray.astype(np.float32) / 255.0
        curr_gray_f = curr_gray.astype(np.float32) / 255.0
        
        flow12 = cv2.optflow.calcOpticalFlowBrox(prev_gray_f, curr_gray_f, None, 
                                                 alpha=self.alpha, gamma=self.gamma, 
                                                 scale_factor=self.scale_factor, 
                                                 inner_iterations=self.inner_iterations, 
                                                 outer_iterations=self.outer_iterations, 
                                                 solver_iterations=self.solver_iterations)
        
        flow21 = cv2.optflow.calcOpticalFlowBrox(curr_gray_f, prev_gray_f, None, 
                                                 alpha=self.alpha, gamma=self.gamma, 
                                                 scale_factor=self.scale_factor, 
                                                 inner_iterations=self.inner_iterations, 
                                                 outer_iterations=self.outer_iterations, 
                                                 solver_iterations=self.solver_iterations)
        
        return flow12, flow21
