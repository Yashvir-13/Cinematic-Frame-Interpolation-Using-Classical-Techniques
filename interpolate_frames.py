import os
import cv2
import numpy as np
import time
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
import shutil

# Import our modules
from utils.video_io import extract_frames, assemble_video, get_video_fps
from utils.warp_and_blend import warp_and_blend
from utils.post_processing import apply_motion_blur, apply_cinematic_look, apply_letterbox
from utils.metrics import calculate_ssim, calculate_frame_difference
from utils.visualization import save_flow_visualization

# Import interpolators
from interpolators.tvl1 import TVL1Interpolator
from interpolators.farneback import FarnebackInterpolator
from interpolators.lucas_kanade import LucasKanadeInterpolator
from interpolators.simpleflow import SimpleFlowInterpolator
from interpolators.deepflow import DeepFlowInterpolator
from interpolators.brox import BroxInterpolator

# --- Configuration ---
CONFIG = {
    "input_video": "fire.mp4",       # Path to input video
    "output_video": "fire_output.mp4", # Path to output video
    "target_fps": 60,                 # Target frame rate (e.g., 60 or 120)
    "method": "deepflow",            # tvl1, farneback, lucas_kanade, simpleflow, deepflow, brox
    "use_gpu": True,                 # Use GPU for warping/blending if available
    "post_processing": {
        "motion_blur": True,
        "cinematic_look": True,
        "letterbox": True,
        "aspect_ratio": 2.35
    },
    "visualization": {
        "save_flow": True,           # Save flow maps for debugging
        "output_dir": "vis_flow"
    },
    "num_threads": 4                  # Number of threads for parallel processing
}

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_interpolator(method: str):
    if method == "tvl1":
        return TVL1Interpolator()
    elif method == "farneback":
        return FarnebackInterpolator()
    elif method == "lucas_kanade":
        return LucasKanadeInterpolator()
    elif method == "simpleflow":
        return SimpleFlowInterpolator()
    elif method == "deepflow":
        return DeepFlowInterpolator()
    elif method == "brox":
        return BroxInterpolator()
    else:
        raise ValueError(f"Unknown method: {method}")

def process_pair(idx, img1_path, img2_path, interpolator, output_dir, multiplier, config):
    """
    Interpolates frames between img1 and img2.
    """
    try:
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        if img1 is None or img2 is None:
            raise ValueError(f"Could not read images: {img1_path}, {img2_path}")
            
        # Compute flow
        # Note: Some interpolators might not be thread-safe if they share internal state.
        # Most OpenCV create* functions return a new object, but let's be safe.
        # If we share the interpolator instance across threads, we must ensure its compute method is stateless or thread-safe.
        # TVL1 and others usually are stateless in their 'calc' method.
        
        flow12, flow21 = interpolator.compute_bidirectional_flow(img1, img2)
        
        # Save flow viz if requested
        if config["visualization"]["save_flow"]:
            vis_dir = config["visualization"]["output_dir"]
            os.makedirs(vis_dir, exist_ok=True)
            save_flow_visualization(flow12, os.path.join(vis_dir, f"flow_{idx:06d}_12.png"))
        
        # Generate intermediate frames
        # multiplier = target_fps / input_fps
        # e.g. 60 / 30 = 2. We need 1 intermediate frame.
        # Total frames for this interval = multiplier.
        # t=0 (img1), t=0.5 (interp), t=1 (img2) -> next interval starts at img2.
        
        # We write img1 first. Then intermediate frames.
        # The next pair will write img2 (which is its img1).
        
        # Output filenames need to be sequential.
        # Input indices: 0, 1, 2...
        # Output indices: 0, 1, 2, 3...
        # If multiplier is 2:
        # Input 0 -> Output 0
        # Interp 0.5 -> Output 1
        # Input 1 -> Output 2
        
        base_out_idx = idx * int(multiplier)
        
        # Save first frame (img1) - apply post-processing
        # But wait, if we process in parallel, we might have race conditions if we write to same file?
        # Filenames are unique based on index, so it's fine.
        
        # Post-process img1
        out_img1 = img1.copy()
        if config["post_processing"]["cinematic_look"]:
            out_img1 = apply_cinematic_look(out_img1)
        if config["post_processing"]["letterbox"]:
            out_img1 = apply_letterbox(out_img1, config["post_processing"]["aspect_ratio"])
            
        cv2.imwrite(os.path.join(output_dir, f"{base_out_idx:06d}.png"), out_img1)
        
        # Generate intermediates
        steps = int(multiplier)
        for i in range(1, steps):
            alpha = i / steps
            
            interp_frame = warp_and_blend(img1, img2, flow12, flow21, alpha, use_gpu=config["use_gpu"])
            
            # Post-processing
            if config["post_processing"]["motion_blur"]:
                # Use flow12 for blur direction? Or average flow?
                # At alpha, flow is blend of flow12 and flow21?
                # Simple approximation: use flow12
                interp_frame = apply_motion_blur(interp_frame, flow12)
                
            if config["post_processing"]["cinematic_look"]:
                interp_frame = apply_cinematic_look(interp_frame)
                
            if config["post_processing"]["letterbox"]:
                interp_frame = apply_letterbox(interp_frame, config["post_processing"]["aspect_ratio"])
            
            out_idx = base_out_idx + i
            cv2.imwrite(os.path.join(output_dir, f"{out_idx:06d}.png"), interp_frame)
            
        return True, idx
        
    except Exception as e:
        logger.error(f"Error processing pair {idx}: {e}")
        return False, idx

def main():
    # 1. Setup
    input_video = CONFIG["input_video"]
    output_video = CONFIG["output_video"]
    
    if not os.path.exists(input_video):
        logger.error(f"Input video not found: {input_video}")
        # Create a dummy video for testing if it doesn't exist
        logger.info("Creating a dummy input video for testing...")
        dummy_frames_dir = "dummy_frames"
        os.makedirs(dummy_frames_dir, exist_ok=True)
        for i in range(30):
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.circle(img, (50 + i*10, 240), 40, (0, 255, 0), -1)
            cv2.imwrite(os.path.join(dummy_frames_dir, f"{i:06d}.png"), img)
        assemble_video(dummy_frames_dir, input_video, 30)
        shutil.rmtree(dummy_frames_dir)
    
    temp_dir = "temp_frames"
    output_frames_dir = "output_frames"
    
    # 2. Extract frames
    extract_frames(input_video, temp_dir)
    
    # 3. Determine params
    input_fps = get_video_fps(input_video)
    target_fps = CONFIG["target_fps"]
    multiplier = target_fps / input_fps
    
    if multiplier < 1:
        logger.warning(f"Target FPS ({target_fps}) is lower than Input FPS ({input_fps}). No interpolation needed.")
        return

    logger.info(f"Interpolating from {input_fps} fps to {target_fps} fps (Multiplier: {multiplier:.2f})")
    
    frames = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.endswith('.png')])
    num_frames = len(frames)
    
    if os.path.exists(output_frames_dir):
        shutil.rmtree(output_frames_dir)
    os.makedirs(output_frames_dir)
    
    # 4. Interpolate
    interpolator = get_interpolator(CONFIG["method"])
    
    # For the last frame, we just copy it (processed)
    # Or we can handle it in the loop if we go up to num_frames - 1
    
    with ThreadPoolExecutor(max_workers=CONFIG["num_threads"]) as executor:
        futures = []
        for i in range(num_frames - 1):
            futures.append(executor.submit(process_pair, i, frames[i], frames[i+1], interpolator, output_frames_dir, multiplier, CONFIG))
            
        # Handle last frame separately
        last_idx = num_frames - 1
        base_out_idx = last_idx * int(multiplier)
        last_img = cv2.imread(frames[last_idx])
        if CONFIG["post_processing"]["cinematic_look"]:
            last_img = apply_cinematic_look(last_img)
        if CONFIG["post_processing"]["letterbox"]:
            last_img = apply_letterbox(last_img, CONFIG["post_processing"]["aspect_ratio"])
        cv2.imwrite(os.path.join(output_frames_dir, f"{base_out_idx:06d}.png"), last_img)
        
        # Wait for completion
        for future in tqdm(as_completed(futures), total=len(futures), desc="Interpolating"):
            success, idx = future.result()
            if not success:
                logger.warning(f"Frame pair {idx} failed.")
                
    # 5. Assemble video
    assemble_video(output_frames_dir, output_video, target_fps)
    
    # 6. Cleanup
    # shutil.rmtree(temp_dir)
    # shutil.rmtree(output_frames_dir)
    
    logger.info("Done!")

if __name__ == "__main__":
    main()
