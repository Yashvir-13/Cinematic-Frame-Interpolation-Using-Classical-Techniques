import cv2
import numpy as np
from typing import Tuple
from .base import BaseInterpolator
import scipy.interpolate

class LucasKanadeInterpolator(BaseInterpolator):
    """
    Lucas-Kanade Optical Flow Interpolator (Grid-based Dense).
    """
    
    def __init__(self, grid_step=8, win_size=(15, 15), max_level=2):
        self.grid_step = grid_step
        self.win_size = win_size
        self.max_level = max_level
        self.lk_params = dict(winSize=win_size,
                              maxLevel=max_level,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    def _compute_dense_flow(self, prev_gray: np.ndarray, curr_gray: np.ndarray) -> np.ndarray:
        h, w = prev_gray.shape
        
        # Generate grid of points
        y, x = np.mgrid[self.grid_step//2:h:self.grid_step, self.grid_step//2:w:self.grid_step].reshape(2, -1).astype(np.float32)
        p0 = np.column_stack((x, y))
        
        # Calculate optical flow
        p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, **self.lk_params)
        
        # Select good points
        good_p0 = p0[st.flatten() == 1]
        good_p1 = p1[st.flatten() == 1]
        
        # Calculate flow vectors
        flow_vecs = good_p1 - good_p0
        
        # Interpolate to dense flow
        # Create a grid for the full image
        grid_x, grid_y = np.mgrid[0:h, 0:w]
        
        # Use LinearNDInterpolator or griddata
        # griddata is easier but can be slow. 
        # For speed, we can use RBF or just simple interpolation if the grid is regular.
        # Since we have a regular grid (mostly), we can try to reshape and resize?
        # But some points might be invalid (st==0).
        
        # Fallback: Create a zero flow map and fill it.
        # Better: Use scipy.interpolate.griddata
        
        if len(good_p0) == 0:
            return np.zeros((h, w, 2), dtype=np.float32)

        # Separate x and y flow
        fx = scipy.interpolate.griddata(good_p0, flow_vecs[:, 0], (grid_y, grid_x), method='linear', fill_value=0)
        fy = scipy.interpolate.griddata(good_p0, flow_vecs[:, 1], (grid_y, grid_x), method='linear', fill_value=0)
        
        flow = np.stack((fx, fy), axis=2).astype(np.float32)
        return flow

    def compute_bidirectional_flow(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes bidirectional optical flow using Lucas-Kanade.
        """
        if img1.ndim == 3:
            prev_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        else:
            prev_gray = img1
            
        if img2.ndim == 3:
            curr_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
        else:
            curr_gray = img2
            
        flow12 = self._compute_dense_flow(prev_gray, curr_gray)
        flow21 = self._compute_dense_flow(curr_gray, prev_gray)
        
        return flow12, flow21
