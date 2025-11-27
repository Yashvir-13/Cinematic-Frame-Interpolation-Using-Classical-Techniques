# Interpolation Method Comparison

Input Video: fire.mp4

## Summary Table
| Method | SSIM | PSNR | LPIPS | MSE | RMSE | MAE |
|---|---|---|---|---|---|---|
| tvl1 | 0.9446 | 29.55 | 0.0017 | 77.32 | 8.64 | 1.98 |
| farneback | 0.9392 | 28.86 | 0.0018 | 94.14 | 9.44 | 2.14 |
| lucas_kanade | 0.9377 | 28.81 | 0.0019 | 94.71 | 9.48 | 2.17 |
| simpleflow | 0.9450 | 29.56 | 0.0017 | 77.75 | 8.65 | 1.98 |
| deepflow | 0.9409 | 29.05 | 0.0017 | 89.64 | 9.22 | 2.10 |

## Visualizations
![SSIM Comparison](compare_ssim.png)
![LPIPS Comparison](compare_lpips.png)
