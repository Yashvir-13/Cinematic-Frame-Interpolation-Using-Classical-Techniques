import cv2
import numpy as np
import logging

# Try importing optional GPU libraries
try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    import cupy as cp
    HAS_CUPY = True
except ImportError:
    HAS_CUPY = False

logger = logging.getLogger(__name__)

def warp_image_cpu(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """
    Warps an image using the provided optical flow field (CPU version).
    
    Args:
        img: Input image (H, W, C) or (H, W).
        flow: Optical flow field (H, W, 2).
        
    Returns:
        Warped image.
    """
    h, w = flow.shape[:2]
    
    # Create a grid of coordinates
    flow_map = np.column_stack(np.meshgrid(np.arange(w), np.arange(h)))
    flow_map = flow_map.reshape(h, w, 2).astype(np.float32)
    
    # Add flow to the grid to get the mapping
    # flow points from target to source (backward flow)
    map_x = flow_map[..., 0] + flow[..., 0]
    map_y = flow_map[..., 1] + flow[..., 1]
    
    return cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def warp_image_torch(img: np.ndarray, flow: np.ndarray, device='cuda') -> np.ndarray:
    """
    Warps an image using PyTorch (GPU version).
    
    Args:
        img: Input image (H, W, C).
        flow: Optical flow field (H, W, 2).
        device: 'cuda' or 'cpu'.
        
    Returns:
        Warped image as numpy array.
    """
    if not HAS_TORCH:
        logger.warning("PyTorch not installed. Falling back to CPU warping.")
        return warp_image_cpu(img, flow)

    h, w = img.shape[:2]
    
    # Convert to tensor
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().to(device) # (1, C, H, W)
    flow_tensor = torch.from_numpy(flow).permute(2, 0, 1).unsqueeze(0).float().to(device) # (1, 2, H, W)
    
    # Create grid
    # grid_sample expects grid in range [-1, 1]
    # flow is in pixels
    
    xx = torch.arange(0, w).view(1, -1).repeat(h, 1)
    yy = torch.arange(0, h).view(-1, 1).repeat(1, w)
    xx = xx.view(1, 1, h, w).repeat(1, 1, 1, 1)
    yy = yy.view(1, 1, h, w).repeat(1, 1, 1, 1)
    grid = torch.cat((xx, yy), 1).float().to(device)
    
    vgrid = grid + flow_tensor
    
    # Normalize to [-1, 1]
    vgrid[:, 0, :, :] = 2.0 * vgrid[:, 0, :, :] / max(w - 1, 1) - 1.0
    vgrid[:, 1, :, :] = 2.0 * vgrid[:, 1, :, :] / max(h - 1, 1) - 1.0
    
    vgrid = vgrid.permute(0, 2, 3, 1) # (1, H, W, 2)
    
    output = F.grid_sample(img_tensor, vgrid, align_corners=True, padding_mode='reflection')
    
    output_np = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    return output_np.astype(img.dtype)

def blend_frames(img1_warped: np.ndarray, img2_warped: np.ndarray, alpha: float) -> np.ndarray:
    """
    Linearly blends two warped images.
    
    Args:
        img1_warped: Warped image from t0.
        img2_warped: Warped image from t1.
        alpha: Blending factor (0.0 to 1.0). 0.0 means img1, 1.0 means img2.
        
    Returns:
        Blended image.
    """
    return cv2.addWeighted(img1_warped, 1 - alpha, img2_warped, alpha, 0)

def warp_and_blend(img1: np.ndarray, img2: np.ndarray, flow12: np.ndarray, flow21: np.ndarray, alpha: float, use_gpu: bool = False) -> np.ndarray:
    """
    High-level function to warp and blend two images.
    
    Args:
        img1: First image.
        img2: Second image.
        flow12: Flow from img1 to img2.
        flow21: Flow from img2 to img1.
        alpha: Time position (0 to 1).
        use_gpu: Whether to use GPU acceleration.
        
    Returns:
        Interpolated image.
    """
    # Approximate intermediate flow
    # flow_t_0 = flow12 * alpha
    # flow_t_1 = flow21 * (1 - alpha)
    
    # Note: Standard backward warping requires flow from Target -> Source.
    # To generate frame It at alpha:
    # We need flow It -> I1 (which is approx -flow12 * alpha)
    # And flow It -> I2 (which is approx -flow21 * (1-alpha))
    
    # A simple approximation for t -> 0 is flow12 * -alpha
    # But better is to project the flow. For simplicity in this classical pipeline,
    # we'll use linear scaling of the optical flow.
    
    # Flow from intermediate frame to img1
    flow_t_1 = flow21 * alpha # This points from t to 1? 
    # Actually, if flow12 points 1->2.
    # We want to sample from 1. So we need offset from t to 1.
    # That is roughly -flow12 * alpha.
    
    # Let's use the standard linear approximation:
    # flow_t_1 = flow12 * (-alpha)
    # flow_t_2 = flow21 * (-(1-alpha))
    # However, we are given bidirectional flows.
    # flow12: 1 -> 2
    # flow21: 2 -> 1
    
    # To warp I1 to It: we need flow It -> I1.
    # If we assume linear motion, It -> I1 is roughly flow21 * alpha ?
    # No, flow21 is 2->1.
    # It -> I1 is roughly - (1->t) = - (1->2 * alpha) = -flow12 * alpha.
    # Or it is flow21 * alpha?
    
    # Let's stick to the symmetric formula often used:
    # Warp I1 with flow = flow12 * alpha (forward warp?) No, we only have backward warp (remap).
    # Backward warp requires: for each pixel in It, where is it in I1?
    # Pos(It) = p
    # Pos(I1) = p + v * (-alpha) where v is velocity 1->2.
    # So flow_t_1 = -flow12 * alpha.
    
    # Pos(I2) = p + v * (1-alpha) where v is velocity 1->2.
    # Or using flow21 (2->1): Pos(I2) = p + flow21 * (-(1-alpha)) ?
    
    # Let's try:
    # flow_target_to_1 = -flow12 * alpha
    # flow_target_to_2 = -flow21 * (1 - alpha)
    
    # Wait, if we use flow12 for both, we ignore flow21.
    # Better:
    # flow_target_to_1 = flow21 * alpha  (Approximation: flow 2->1 scaled by alpha takes us from t->1? No. 2->1 takes us from 2 to 1. alpha is fraction from 1 to 2.)
    
    # Correct linear approximation with bidirectional flow:
    # flow_t_1 = (1 - alpha) * flow21 + alpha * (-flow12) ? No.
    
    # Let's use the simple scaling assumption which is robust enough for small motions:
    # flow_t_1 = -flow12 * alpha
    # flow_t_2 = -flow21 * (1 - alpha)
    
    # Refined:
    # flow_t_1 = flow21 * alpha  <-- If flow21 is vector from 2 to 1. Then at alpha (close to 0), we want small vector.
    # If alpha=0 (at frame 1), flow=0. If alpha=1 (at frame 2), flow=flow21.
    # So flow_t_1 = flow21 * alpha seems to map It to I1?
    # Let's check: Pixel at It. We want to find it in I1.
    # If object moves 10px right (1->2). flow12 = (+10, 0). flow21 = (-10, 0).
    # At alpha=0.5. Object is at +5px relative to I1.
    # To find it in I1, we need to look -5px.
    # flow21 * alpha = (-10) * 0.5 = -5. Correct.
    
    # So:
    # flow_t_1 = flow21 * alpha
    # flow_t_2 = flow12 * (1 - alpha)
    
    # Check flow_t_2:
    # Object at +5px. We want to find it in I2 (at +10px).
    # We need to look +5px.
    # flow12 * (1-alpha) = (+10) * 0.5 = +5. Correct.
    
    flow_t_1 = flow21 * alpha
    flow_t_2 = flow12 * (1 - alpha)
    
    if use_gpu and HAS_TORCH:
        warped1 = warp_image_torch(img1, flow_t_1)
        warped2 = warp_image_torch(img2, flow_t_2)
    else:
        warped1 = warp_image_cpu(img1, flow_t_1)
        warped2 = warp_image_cpu(img2, flow_t_2)
        
    return blend_frames(warped1, warped2, alpha)
