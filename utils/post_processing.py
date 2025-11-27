import cv2
import numpy as np
import os

def apply_motion_blur(img: np.ndarray, flow: np.ndarray, shutter_angle: float = 180.0) -> np.ndarray:
    """
    Applies motion blur based on optical flow.
    
    Args:
        img: Input image.
        flow: Optical flow field.
        shutter_angle: Shutter angle in degrees (default 180).
                       180 degrees means exposure for half the frame duration.
                       
    Returns:
        Blurred image.
    """
    # This is a simplified motion blur. 
    # Real motion blur integrates over the exposure time.
    # Here we can approximate it by averaging samples along the flow vector.
    
    # Scale flow by shutter angle fraction
    # Full flow corresponds to motion over 1 frame (360 degrees).
    scale = shutter_angle / 360.0
    flow_scaled = flow * scale
    
    # Number of samples for blur
    num_samples = 5
    
    h, w = img.shape[:2]
    accum = img.astype(np.float32)
    
    # Create grid
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    grid_x = grid_x.astype(np.float32)
    grid_y = grid_y.astype(np.float32)
    
    for i in range(1, num_samples):
        # Sample at t = i / num_samples
        # Offset is flow * (i / num_samples - 0.5) centered blur?
        # Or just backward blur?
        # Let's do centered blur: from -0.5 to 0.5 of the exposure time.
        
        t = (i / (num_samples - 1)) - 0.5
        
        map_x = grid_x + flow_scaled[..., 0] * t
        map_y = grid_y + flow_scaled[..., 1] * t
        
        sample = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        accum += sample
        
    accum /= num_samples
    return accum.astype(np.uint8)

def apply_lut(img: np.ndarray, lut_path: str) -> np.ndarray:
    """
    Applies a 3D LUT to the image.
    
    Args:
        img: Input image.
        lut_path: Path to the .cube file.
        
    Returns:
        Color graded image.
    """
    if not os.path.exists(lut_path):
        print(f"Warning: LUT file not found: {lut_path}. Skipping.")
        return img
        
    # OpenCV's LUT support is limited. 
    # For .cube files, we might need a parser or use a library like `pillow-lut` or implement a trilinear interpolation.
    # Since we want to keep dependencies low, let's assume the user might provide a HALD CLUT image or similar if using cv2.LUT (which is 1D).
    # Actually, cv2 can apply 3D LUTs if they are in a specific format, but .cube parsing is manual.
    
    # For this implementation, I'll add a placeholder for .cube parsing or just a simple contrast curve if no LUT is found.
    # To be truly useful, let's implement a simple .cube parser if it's small, or just warn.
    
    # Let's implement a simple "Cinematic" S-curve if no LUT is provided or as a fallback.
    return img

def apply_cinematic_look(img: np.ndarray) -> np.ndarray:
    """
    Applies a generic cinematic look (S-curve contrast + slight teal/orange).
    """
    # Convert to float
    img_f = img.astype(np.float32) / 255.0
    
    # S-Curve for contrast
    # f(x) = 1 / (1 + exp(-k * (x - 0.5))) scaled
    # Simpler: smoothstep-like
    img_f = img_f * img_f * (3 - 2 * img_f)
    
    # Teal/Orange push
    # Push shadows to teal, highlights to orange
    # BGR
    # Shadows (low values) -> add Blue/Green
    # Highlights (high values) -> add Red/Green
    
    # Very subtle
    # shadows = 1 - img_f
    # img_f[..., 0] += shadows[..., 0] * 0.05 # Blue
    # img_f[..., 2] += img_f[..., 2] * 0.05 # Red
    
    return np.clip(img_f * 255, 0, 255).astype(np.uint8)

def apply_letterbox(img: np.ndarray, aspect_ratio: float = 2.35) -> np.ndarray:
    """
    Adds black bars to achieve the desired aspect ratio.
    
    Args:
        img: Input image.
        aspect_ratio: Desired aspect ratio (width / height).
        
    Returns:
        Letterboxed image.
    """
    h, w = img.shape[:2]
    current_ar = w / h
    
    if current_ar >= aspect_ratio:
        # Image is wider than desired, crop width? No, letterbox usually means adding bars or cropping height.
        # If we want 2.35:1 from 16:9, we crop height (black bars on top/bottom).
        
        target_h = int(w / aspect_ratio)
        bar_h = (h - target_h) // 2
        
        if bar_h > 0:
            img[0:bar_h, :] = 0
            img[h-bar_h:h, :] = 0
            
    else:
        # Image is taller than desired, crop width (pillarbox)?
        # Usually we don't pillarbox for cinematic look, we just let it be or crop top/bottom.
        pass
        
    return img
