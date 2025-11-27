import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import csv
from utils.metrics import calculate_ssim, calculate_psnr, calculate_mse, calculate_rmse, calculate_mae, calculate_lpips
from utils.video_io import extract_frames

def generate_report(original_video: str, interpolated_video: str, output_report: str):
    """
    Generates a comparison report between original and interpolated videos.
    Note: Since interpolated video has more frames, we compare frames that align in time.
    """
    print("Generating comparison report...")
    
    # Extract frames
    orig_dir = "report_orig"
    interp_dir = "report_interp"
    
    extract_frames(original_video, orig_dir)
    extract_frames(interpolated_video, interp_dir)
    
    orig_frames = sorted([os.path.join(orig_dir, f) for f in os.listdir(orig_dir) if f.endswith('.png')])
    interp_frames = sorted([os.path.join(interp_dir, f) for f in os.listdir(interp_dir) if f.endswith('.png')])
    
    # Assuming 2x interpolation, orig frame i corresponds to interp frame i*2
    # We can calculate metrics for these matching frames to see how much quality loss occurred due to re-encoding/processing
    # But more interestingly, we want to visualize the flow or smoothness.
    
    # For this report, we'll calculate SSIM between original frames and their corresponding frames in the output.
    metrics_data = []
    
    multiplier = len(interp_frames) / len(orig_frames)
    
    print(f"Calculating metrics for {len(orig_frames)} frames...")
    for i, orig_path in enumerate(orig_frames):
        interp_idx = int(i * multiplier)
        if interp_idx >= len(interp_frames):
            break
            
        interp_path = interp_frames[interp_idx]
        
        img_orig = cv2.imread(orig_path)
        img_interp = cv2.imread(interp_path)
        
        # Resize interp to orig if needed (should be same size)
        if img_orig.shape != img_interp.shape:
            img_interp = cv2.resize(img_interp, (img_orig.shape[1], img_orig.shape[0]))
            
        ssim_val = calculate_ssim(img_orig, img_interp)
        psnr_val = calculate_psnr(img_orig, img_interp)
        mse_val = calculate_mse(img_orig, img_interp)
        rmse_val = calculate_rmse(img_orig, img_interp)
        mae_val = calculate_mae(img_orig, img_interp)
        lpips_val = calculate_lpips(img_orig, img_interp)
        
        metrics_data.append({
            "frame": i,
            "ssim": ssim_val,
            "psnr": psnr_val,
            "mse": mse_val,
            "rmse": rmse_val,
            "mae": mae_val,
            "lpips": lpips_val
        })
        
    # Calculate averages
    avg_ssim = np.mean([d["ssim"] for d in metrics_data])
    avg_psnr = np.mean([d["psnr"] for d in metrics_data])
    avg_mse = np.mean([d["mse"] for d in metrics_data])
    avg_rmse = np.mean([d["rmse"] for d in metrics_data])
    avg_mae = np.mean([d["mae"] for d in metrics_data])
    avg_lpips = np.mean([d["lpips"] for d in metrics_data])
    
    # Save CSV
    csv_path = output_report.replace(".md", ".csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "ssim", "psnr", "mse", "rmse", "mae", "lpips"])
        writer.writeheader()
        writer.writerows(metrics_data)
    print(f"Detailed metrics saved to {csv_path}")

    # Create plots
    frames = [d["frame"] for d in metrics_data]
    
    # Plot 1: SSIM & PSNR
    fig, ax1 = plt.subplots(figsize=(10, 5))
    
    color = 'tab:blue'
    ax1.set_xlabel('Frame Index')
    ax1.set_ylabel('SSIM', color=color)
    ax1.plot(frames, [d["ssim"] for d in metrics_data], color=color, label='SSIM')
    ax1.tick_params(axis='y', labelcolor=color)
    
    ax2 = ax1.twinx()
    color = 'tab:red'
    ax2.set_ylabel('PSNR (dB)', color=color)
    ax2.plot(frames, [d["psnr"] for d in metrics_data], color=color, label='PSNR')
    ax2.tick_params(axis='y', labelcolor=color)
    
    plt.title('Frame Quality: SSIM & PSNR')
    fig.tight_layout()
    plt.savefig("quality_plot_ssim_psnr.png")
    plt.close()

    # Plot 2: Error Metrics (MSE, RMSE, MAE)
    plt.figure(figsize=(10, 5))
    plt.plot(frames, [d["mse"] for d in metrics_data], label='MSE')
    plt.plot(frames, [d["rmse"] for d in metrics_data], label='RMSE')
    plt.plot(frames, [d["mae"] for d in metrics_data], label='MAE')
    plt.title('Error Metrics')
    plt.xlabel('Frame Index')
    plt.ylabel('Error Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("quality_plot_errors.png")
    plt.close()

    # Plot 3: LPIPS
    plt.figure(figsize=(10, 5))
    plt.plot(frames, [d["lpips"] for d in metrics_data], label='LPIPS', color='purple')
    plt.title(f'Perceptual Quality (Avg LPIPS: {avg_lpips:.4f})')
    plt.xlabel('Frame Index')
    plt.ylabel('LPIPS Score (Lower is Better)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("quality_plot_lpips.png")
    plt.close()
    
    with open(output_report, "w") as f:
        f.write("# Interpolation Comparison Report\n\n")
        f.write(f"- **Original Video**: {original_video}\n")
        f.write(f"- **Interpolated Video**: {interpolated_video}\n")
        f.write(f"- **Multiplier**: {multiplier:.2f}x\n")
        f.write("## Summary Metrics\n")
        f.write("| Metric | Average Value | Interpretation |\n")
        f.write("|---|---|---|\n")
        f.write(f"| **SSIM** | {avg_ssim:.4f} | Higher is better |\n")
        f.write(f"| **PSNR** | {avg_psnr:.2f} dB | Higher is better |\n")
        f.write(f"| **LPIPS** | {avg_lpips:.4f} | Lower is better |\n")
        f.write(f"| **MSE** | {avg_mse:.4f} | Lower is better |\n")
        f.write(f"| **RMSE** | {avg_rmse:.4f} | Lower is better |\n")
        f.write(f"| **MAE** | {avg_mae:.4f} | Lower is better |\n\n")
        
        f.write("## Visualizations\n")
        f.write("### Structural Similarity & Peak Signal-to-Noise Ratio\n")
        f.write("![SSIM & PSNR](quality_plot_ssim_psnr.png)\n\n")
        f.write("### Perceptual Quality (LPIPS)\n")
        f.write("![LPIPS](quality_plot_lpips.png)\n\n")
        f.write("### Error Metrics (MSE, RMSE, MAE)\n")
        f.write("![Error Metrics](quality_plot_errors.png)\n\n")
        
        f.write("## Raw Data\n")
        f.write(f"Detailed per-frame metrics available in [{os.path.basename(csv_path)}]({os.path.basename(csv_path)})\n")
        
    print(f"Report saved to {output_report}")
    
    # Cleanup
    import shutil
    shutil.rmtree(orig_dir)
    shutil.rmtree(interp_dir)

if __name__ == "__main__":
    generate_report("fire.mp4", "fire_output.mp4", "comparison_report.md")
