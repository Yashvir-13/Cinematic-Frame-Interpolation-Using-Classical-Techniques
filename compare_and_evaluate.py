import os
import cv2
import numpy as np
import logging
import shutil
import csv
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# Import utils
from utils.video_io import extract_frames, assemble_video, get_video_fps
from utils.warp_and_blend import warp_and_blend
from utils.post_processing import apply_motion_blur, apply_cinematic_look, apply_letterbox
from utils.metrics import calculate_ssim, calculate_psnr, calculate_mse, calculate_rmse, calculate_mae, calculate_lpips

# Import interpolators
from interpolators.tvl1 import TVL1Interpolator
from interpolators.farneback import FarnebackInterpolator
from interpolators.lucas_kanade import LucasKanadeInterpolator
from interpolators.simpleflow import SimpleFlowInterpolator
from interpolators.deepflow import DeepFlowInterpolator
from interpolators.brox import BroxInterpolator

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

METHODS = ["tvl1", "farneback", "lucas_kanade", "simpleflow", "deepflow", "brox"]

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
    try:
        img1 = cv2.imread(img1_path)
        img2 = cv2.imread(img2_path)
        
        if img1 is None or img2 is None:
            raise ValueError(f"Could not read images: {img1_path}, {img2_path}")
            
        flow12, flow21 = interpolator.compute_bidirectional_flow(img1, img2)
        
        base_out_idx = idx * int(multiplier)
        
        # Save first frame (img1)
        out_img1 = img1.copy()
        # Apply post-processing if configured (skipping for pure comparison usually, but let's keep it consistent)
        # Actually for comparison, we might want raw interpolation quality? 
        # But the user asked to "interpolate using all available techniques", implying the full pipeline.
        # Let's keep post-processing minimal or consistent.
        
        cv2.imwrite(os.path.join(output_dir, f"{base_out_idx:06d}.png"), out_img1)
        
        steps = int(multiplier)
        for i in range(1, steps):
            alpha = i / steps
            interp_frame = warp_and_blend(img1, img2, flow12, flow21, alpha, use_gpu=True)
            
            # Optional: Motion blur could be added here
            
            out_idx = base_out_idx + i
            cv2.imwrite(os.path.join(output_dir, f"{out_idx:06d}.png"), interp_frame)
            
        return True, idx
    except Exception as e:
        logger.error(f"Error processing pair {idx}: {e}")
        return False, idx

def interpolate_video(input_video, output_video, method, target_fps=60):
    logger.info(f"Starting interpolation with method: {method}")
    
    temp_dir = f"temp_frames_{method}"
    output_frames_dir = f"output_frames_{method}"
    
    if os.path.exists(temp_dir): shutil.rmtree(temp_dir)
    if os.path.exists(output_frames_dir): shutil.rmtree(output_frames_dir)
    
    extract_frames(input_video, temp_dir)
    
    input_fps = get_video_fps(input_video)
    multiplier = target_fps / input_fps
    
    frames = sorted([os.path.join(temp_dir, f) for f in os.listdir(temp_dir) if f.endswith('.png')])
    num_frames = len(frames)
    
    os.makedirs(output_frames_dir, exist_ok=True)
    
    interpolator = get_interpolator(method)
    
    # Run interpolation
    # Using fewer threads to avoid OOM with multiple heavy models if run in parallel (though we run methods sequentially)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = []
        for i in range(num_frames - 1):
            futures.append(executor.submit(process_pair, i, frames[i], frames[i+1], interpolator, output_frames_dir, multiplier, {}))
            
        # Handle last frame
        last_idx = num_frames - 1
        base_out_idx = last_idx * int(multiplier)
        last_img = cv2.imread(frames[last_idx])
        cv2.imwrite(os.path.join(output_frames_dir, f"{base_out_idx:06d}.png"), last_img)
        
        for future in tqdm(as_completed(futures), total=len(futures), desc=f"Interpolating ({method})"):
            future.result()
            
    assemble_video(output_frames_dir, output_video, target_fps)
    
    # Cleanup
    shutil.rmtree(temp_dir)
    shutil.rmtree(output_frames_dir)
    logger.info(f"Finished {method}, saved to {output_video}")

def evaluate_video(original_video, interpolated_video):
    logger.info(f"Evaluating {interpolated_video}...")
    
    orig_dir = "eval_orig"
    interp_dir = "eval_interp"
    
    if os.path.exists(orig_dir): shutil.rmtree(orig_dir)
    if os.path.exists(interp_dir): shutil.rmtree(interp_dir)
    
    extract_frames(original_video, orig_dir)
    extract_frames(interpolated_video, interp_dir)
    
    orig_frames = sorted([os.path.join(orig_dir, f) for f in os.listdir(orig_dir) if f.endswith('.png')])
    interp_frames = sorted([os.path.join(interp_dir, f) for f in os.listdir(interp_dir) if f.endswith('.png')])
    
    multiplier = len(interp_frames) / len(orig_frames)
    
    metrics = {
        "ssim": [], "psnr": [], "mse": [], "rmse": [], "mae": [], "lpips": []
    }
    
    for i, orig_path in enumerate(orig_frames):
        interp_idx = int(i * multiplier)
        if interp_idx >= len(interp_frames): break
        
        img_orig = cv2.imread(orig_path)
        img_interp = cv2.imread(interp_frames[interp_idx])
        
        if img_orig.shape != img_interp.shape:
            img_interp = cv2.resize(img_interp, (img_orig.shape[1], img_orig.shape[0]))
            
        metrics["ssim"].append(calculate_ssim(img_orig, img_interp))
        metrics["psnr"].append(calculate_psnr(img_orig, img_interp))
        metrics["mse"].append(calculate_mse(img_orig, img_interp))
        metrics["rmse"].append(calculate_rmse(img_orig, img_interp))
        metrics["mae"].append(calculate_mae(img_orig, img_interp))
        metrics["lpips"].append(calculate_lpips(img_orig, img_interp))
        
    avg_metrics = {k: np.mean(v) for k, v in metrics.items()}
    
    shutil.rmtree(orig_dir)
    shutil.rmtree(interp_dir)
    
    return avg_metrics

def main():
    input_video = "fire.mp4" # Default or arg
    target_fps = 60
    
    results = []
    
    # 1. Run all interpolators
    for method in METHODS:
        output_video = f"output_{method}.mp4"
        try:
            interpolate_video(input_video, output_video, method, target_fps)
            
            # 2. Evaluate
            metrics = evaluate_video(input_video, output_video)
            metrics["method"] = method
            results.append(metrics)
            
        except Exception as e:
            logger.error(f"Failed method {method}: {e}")
            
    # 3. Generate Report
    report_file = "comparison_summary.md"
    csv_file = "comparison_summary.csv"
    
    # Save CSV
    keys = ["method", "ssim", "psnr", "mse", "rmse", "mae", "lpips"]
    with open(csv_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)
        
    # Generate Plots
    methods = [r["method"] for r in results]
    
    # Plot SSIM
    plt.figure(figsize=(10, 6))
    plt.bar(methods, [r["ssim"] for r in results], color='skyblue')
    plt.title("SSIM Comparison (Higher is Better)")
    plt.ylabel("SSIM")
    plt.savefig("compare_ssim.png")
    plt.close()
    
    # Plot LPIPS
    plt.figure(figsize=(10, 6))
    plt.bar(methods, [r["lpips"] for r in results], color='salmon')
    plt.title("LPIPS Comparison (Lower is Better)")
    plt.ylabel("LPIPS")
    plt.savefig("compare_lpips.png")
    plt.close()
    
    # Write Markdown Report
    with open(report_file, "w") as f:
        f.write("# Interpolation Method Comparison\n\n")
        f.write(f"Input Video: {input_video}\n\n")
        f.write("## Summary Table\n")
        f.write("| Method | SSIM | PSNR | LPIPS | MSE | RMSE | MAE |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in results:
            f.write(f"| {r['method']} | {r['ssim']:.4f} | {r['psnr']:.2f} | {r['lpips']:.4f} | {r['mse']:.2f} | {r['rmse']:.2f} | {r['mae']:.2f} |\n")
            
        f.write("\n## Visualizations\n")
        f.write("![SSIM Comparison](compare_ssim.png)\n")
        f.write("![LPIPS Comparison](compare_lpips.png)\n")
        
    logger.info(f"Comparison complete. Report saved to {report_file}")

if __name__ == "__main__":
    main()
