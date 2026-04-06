import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.exposure import match_histograms


# PRE-PROCESSING
def homogenize_images(base, original_distorted, aligned_target):
    """
    Standardizes intensity and visualizes the 4-stage audit trail.
    """
    print("[ACTION] Synchronizing Intensities: Histogram Specification.")
    # Match colors of Aligned space to the Baseline reference
    target_matched = match_histograms(aligned_target, base, channel_axis=-1)
    
    b_gray = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY)
    t_gray = cv2.cvtColor(target_matched, cv2.COLOR_RGB2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    b_homo = cv2.GaussianBlur(clahe.apply(b_gray), (5, 5), 0)
    t_homo = cv2.GaussianBlur(clahe.apply(t_gray), (5, 5), 0)

    # FIGURE: Comprehensive 4-Panel Workflow
    fig, axes = plt.subplots(1, 4, figsize=(24, 6))
    axes[0].imshow(base); axes[0].set_title("1. Baseline Artwork")
    axes[1].imshow(original_distorted); axes[1].set_title("2. Distorted Artwork (Raw)")
    axes[2].imshow(aligned_target); axes[2].set_title("3. Distorted Artwork (Aligned in Baseline Space)")
    axes[3].imshow(target_matched); axes[3].set_title("4. Distorted Artwork (Intensity Corrected)")
    for ax in axes: ax.axis('off')
    plt.tight_layout(); plt.show()

    return b_homo, t_homo, target_matched

def align_images_multi_approach(base_roi, target_img):
    sift = cv2.SIFT_create(nfeatures=10000)
    kp1, des1 = sift.detectAndCompute(base_roi, None)
    kp2, des2 = sift.detectAndCompute(target_img, None)
    matches = cv2.FlannBasedMatcher(dict(algorithm=1), dict(checks=100)).knnMatch(des1, des2, k=2)
    good = [m for m, n in matches if m.distance < 0.65 * n.distance]
    if len(good) > 20:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        H, _ = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        return cv2.warpPerspective(target_img, H, (base_roi.shape[1], base_roi.shape[0]))
    return None
