import cv2
import numpy as np
import matplotlib.pyplot as plt

def flow_to_color(flow: np.ndarray) -> np.ndarray:
    """
    Converts optical flow to a color image (HSV).
    
    Args:
        flow: Optical flow field (H, W, 2).
        
    Returns:
        BGR image visualizing the flow.
    """
    h, w = flow.shape[:2]
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 1] = 255
    
    mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    
    # Angle to Hue
    hsv[..., 0] = ang * 180 / np.pi / 2
    
    # Magnitude to Value
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
    
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr

def visualize_flow_heatmap(flow: np.ndarray) -> np.ndarray:
    """
    Creates a heatmap of flow magnitude.
    
    Args:
        flow: Optical flow field (H, W, 2).
        
    Returns:
        BGR heatmap image.
    """
    mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    
    # Normalize magnitude
    mag_norm = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    heatmap = cv2.applyColorMap(mag_norm, cv2.COLORMAP_JET)
    return heatmap

def save_flow_visualization(flow: np.ndarray, output_path: str):
    """
    Saves the flow visualization to a file.
    
    Args:
        flow: Optical flow field.
        output_path: Path to save the image.
    """
    vis = flow_to_color(flow)
    cv2.imwrite(output_path, vis)
