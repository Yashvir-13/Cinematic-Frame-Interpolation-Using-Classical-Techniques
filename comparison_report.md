# Interpolation Comparison Report

- **Original Video**: fire.mp4
- **Interpolated Video**: fire_output.mp4
- **Multiplier**: 2.00x
## Summary Metrics
| Metric | Average Value | Interpretation |
|---|---|---|
| **SSIM** | 0.8774 | Higher is better |
| **PSNR** | 26.62 dB | Higher is better |
| **LPIPS** | 0.0032 | Lower is better |
| **MSE** | 148.5705 | Lower is better |
| **RMSE** | 12.0364 | Lower is better |
| **MAE** | 3.7859 | Lower is better |

## Visualizations
### Structural Similarity & Peak Signal-to-Noise Ratio
![SSIM & PSNR](quality_plot_ssim_psnr.png)

### Perceptual Quality (LPIPS)
![LPIPS](quality_plot_lpips.png)

### Error Metrics (MSE, RMSE, MAE)
![Error Metrics](quality_plot_errors.png)

## Raw Data
Detailed per-frame metrics available in [comparison_report.csv](comparison_report.csv)
