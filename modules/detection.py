
import cv2
from .processing import homogenize_images
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity as ssim
from skimage.exposure import match_histograms


# DETECTION: Comparative Analysis
def compare_artworks(base, original_distorted, aligned, gt_mask=None):
    """
    BASELINE DETECTOR: Uses SSIM and Triangle/Adaptive thresholding.
    """    
    # Sync Frames with the 4-panel diagnostic
    b_homo, t_homo, target_matched = homogenize_images(base, original_distorted, aligned)

    # Structural Difference (SSIM)
    _, s_map = ssim(b_homo, t_homo, full=True, win_size=7)
    s_u8 = ((1.0 - s_map) * 255).astype(np.uint8)
    s_denoised = cv2.medianBlur(s_u8, 5)

    # THRESHOLDING
    thresh_val, s_binary = cv2.threshold(s_denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    print(f"[INFO] Applied Triangle Threshold: {thresh_val}")

    # Morphology
    kernel = np.ones((5,5), np.uint8)
    s_clean_mask = cv2.morphologyEx(s_binary, cv2.MORPH_OPEN, kernel)
    
    # Metric Calculation
    if gt_mask is not None:
        gt_res = cv2.resize(gt_mask, (s_clean_mask.shape[1], s_clean_mask.shape[0])).astype(np.uint8)
        intersection = np.logical_and(gt_res, s_clean_mask).sum()
        union = np.logical_or(gt_res, s_clean_mask).sum()
        iou = intersection / union if union > 0 else 0
        print(f"[METRIC] Jaccard Similarity (IoU): {iou:.4f}")

    # Heatmap Generation
    s_norm = cv2.normalize(s_denoised, None, 0, 255, cv2.NORM_MINMAX)
    s_heat_bgr = cv2.applyColorMap(s_norm, cv2.COLORMAP_HOT)
    s_heatmap_rgb = cv2.cvtColor(s_heat_bgr, cv2.COLOR_BGR2RGB)
    
    # Diagnostics Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(s_clean_mask, cmap='gray'); axes[0].set_title(f"Baseline Mask)")
    axes[1].imshow(s_heatmap_rgb); axes[1].set_title(f"Baseline Heatmap")
    for ax in axes: ax.axis('off')
    plt.suptitle(f"Algorithm: Baseline SSIM)", fontsize=16)
    plt.show()

    return s_heatmap_rgb, s_clean_mask

def compare_artworks_gradient_zscore(base, original_distorted, aligned, gt_mask=None, z_thresh=1.96):
    """
    DETECTOR: Multi-scale Gradient Energy + Statistical Z-Score Outliers.
    """
    print(f"\n[RUNNING] Approach: Gradient-Zscore (Z-Threshold={z_thresh})")
    
    # Sync Frames (Stay with successful 4-panel diagnostic)
    b_homo, t_homo, target_matched = homogenize_images(base, original_distorted, aligned)

    # FEATURE EXTRACTION: Sobel Gradients (Directional Edge Energy)
    grad_b = cv2.addWeighted(cv2.Sobel(b_homo, cv2.CV_32F, 1, 0), 0.5, 
                             cv2.Sobel(b_homo, cv2.CV_32F, 0, 1), 0.5, 0)
    grad_t = cv2.addWeighted(cv2.Sobel(t_homo, cv2.CV_32F, 1, 0), 0.5, 
                             cv2.Sobel(t_homo, cv2.CV_32F, 0, 1), 0.5, 0)

    # Multiscale Differencing (Sigma Pyramid)
    diff_map = np.zeros_like(grad_b)
    for sigma in [1, 3, 5]:
        b_blur = cv2.GaussianBlur(grad_b, (0,0), sigma)
        t_blur = cv2.GaussianBlur(grad_t, (0,0), sigma)
        diff_map += cv2.absdiff(b_blur, t_blur)

    # STATISTICAL THRESHOLDING (Z-Score)
    # Detects varnish/cracks as statistical outliers from the 'normal' painting texture
    mean, std = cv2.meanStdDev(diff_map)
    threshold = mean[0][0] + (z_thresh * std[0][0])
    s_binary = (diff_map > threshold).astype(np.uint8) * 255
    print(f"[INFO] Statistical Z-Threshold Value: {threshold:.2f}")

    # Morphology (Opening to remove pixel jitter)
    kernel = np.ones((5,5), np.uint8)
    s_clean_mask = cv2.morphologyEx(s_binary, cv2.MORPH_OPEN, kernel)
    
    # Metric Calculation
    if gt_mask is not None:
        gt_res = cv2.resize(gt_mask, (s_clean_mask.shape[1], s_clean_mask.shape[0])).astype(np.uint8)
        intersection = np.logical_and(gt_res, s_clean_mask).sum()
        union = np.logical_or(gt_res, s_clean_mask).sum()
        iou = intersection / union if union > 0 else 0
        print(f"[METRIC] Jaccard Similarity (IoU): {iou:.4f}")

    # High-Definition Heatmap (Log-scaled for subtle varnish visibility)
    s_log = np.log1p(diff_map)
    s_norm = cv2.normalize(s_log, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    s_heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(s_norm, cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB)

    # Diagnostics Plot (Matching the Baseline structure)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(s_clean_mask, cmap='gray'); axes[0].set_title("Mask (Gradient-Z)")
    axes[1].imshow(s_heatmap_rgb); axes[1].set_title("Heatmap (Gradient-Z)")
    for ax in axes: ax.axis('off')
    plt.suptitle(f"Algorithm: Gradient-Zscore", fontsize=16)
    plt.show()

    return s_heatmap_rgb, s_clean_mask



def compare_artworks_fractal_texture(base, original_distorted, aligned, gt_mask=None):
    """
    ULTRA-SENSITIVE DETECTOR: Local Entropy & Fractal Variance Analysis.
    Best for finding chemical shifts like 0.3 varnish that don't have sharp edges.
    """
    print(f"\n[RUNNING] Fractal-Texture Approach: Analyzing Surface Roughness")
    
    # Intensity Sync
    b_homo, t_homo, target_matched = homogenize_images(base, original_distorted, aligned)

    # FEATURE: Local Entropy (Measure of Texture Complexity)
    # We use a 5x5 window to calculate how 'busy' the texture is.
    def get_local_variance(img, win=5):
        mu = cv2.blur(img, (win, win))
        mu2 = cv2.blur(img*img, (win, win))
        return np.sqrt(np.maximum(0, mu2 - mu*mu))

    var_b = get_local_variance(b_homo.astype(np.float32))
    var_t = get_local_variance(t_homo.astype(np.float32))

    # Residual Complexity Map
    # This finds where the 'roughness' of the paint has been 'smoothed' by varnish
    texture_diff = cv2.absdiff(var_b, var_t)
    
    # ADAPTIVE TRIANGLE (The Best of both worlds)
    # We apply Triangle thresholding to the Texture Map instead of the Pixel Map
    s_denoised = cv2.medianBlur(texture_diff.astype(np.uint8), 5)
    thresh_val, s_binary = cv2.threshold(s_denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    
    # Morphology: Close gaps to create solid regions
    kernel = np.ones((9,9), np.uint8)
    s_clean_mask = cv2.morphologyEx(s_binary, cv2.MORPH_CLOSE, kernel)

    # Jaccard Metric
    if gt_mask is not None:
        gt_res = cv2.resize(gt_mask, (s_clean_mask.shape[1], s_clean_mask.shape[0])).astype(np.uint8)
        intersection = np.logical_and(gt_res, s_clean_mask).sum()
        union = np.logical_or(gt_res, s_clean_mask).sum()
        iou = intersection / union if union > 0 else 0
        print(f"[FRACTAL METRIC] Jaccard Similarity (IoU): {iou:.4f}")

    # Heatmap (Log-Stretched for display)
    s_norm = cv2.normalize(np.log1p(texture_diff), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    s_heatmap_rgb = cv2.cvtColor(cv2.applyColorMap(s_norm, cv2.COLORMAP_HOT), cv2.COLOR_BGR2RGB)

    # Diagnostics
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(s_clean_mask, cmap='gray'); axes[0].set_title("Fractal-Texture Mask")
    axes[1].imshow(s_heatmap_rgb); axes[1].set_title("Roughness Residual Heatmap")
    plt.suptitle("Algorithm: Fractal-Texture Analysis", fontsize=16)
    plt.show()

    return s_heatmap_rgb, s_clean_mask

