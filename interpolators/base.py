from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np

class BaseInterpolator(ABC):
    """
    Abstract base class for optical flow interpolators.
    """
    
    @abstractmethod
    def compute_bidirectional_flow(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Computes bidirectional optical flow between two images.
        
        Args:
            img1: First image (H, W, C) or (H, W).
            img2: Second image (H, W, C) or (H, W).
            
        Returns:
            Tuple containing:
                - flow12: Flow from img1 to img2 (H, W, 2).
                - flow21: Flow from img2 to img1 (H, W, 2).
        """
        pass
