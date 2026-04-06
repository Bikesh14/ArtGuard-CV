
import cv2
import numpy as np
import matplotlib.pyplot as plt

# SYNTHESIS: Generate synthetic damage with precise GT mask
def synthesize_artwork_damage(image_path, varnish=0.6, lighting=0.6, tilt=0.12, num_cracks=5):
    """
    Simulates physical degradation and environmental distortions with line-by-line status.
    Returns: Baseline image, Distorted Scene, and Ground Truth Feature Mask.
    """
    print(f"\n[1] Loading Baseline Artwork from: {image_path}")
    raw_img = cv2.imread(image_path)
    if raw_img is None: 
        raise FileNotFoundError(f"CRITICAL: Missing file at {image_path}")
    raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    
    h, w = raw_img.shape[:2]
    mid_h, mid_w = h // 2, w // 2
    
    # --- PHYSICAL DEGRADATION ---
    print(f"[2] Applying Chemical Varnish: Intensity={varnish}, Quadrant=Top-Left")
    damaged_float = raw_img.copy().astype(np.float32) / 255.0
    v_map = cv2.resize(np.random.rand(30, 30).astype(np.float32), (mid_w, mid_h))
    v_col = np.array([0.85, 0.70, 0.30], dtype=np.float32) 
    for c in range(3):
        damaged_float[:mid_h, :mid_w, c] = (damaged_float[:mid_h, :mid_w, c] * (1 - varnish * v_map) + 
                                            (v_col[c] * varnish * v_map))

    damaged_u8 = np.clip(damaged_float * 255, 0, 255).astype(np.uint8)

    print(f"[3] Adding Structural Noise: Drawing {num_cracks} randomized pigment cracks.")
    for i in range(num_cracks):
        start_pt = (np.random.randint(0, mid_w), np.random.randint(0, mid_h))
        end_pt = (np.random.randint(0, mid_w), np.random.randint(0, mid_h))
        thickness = np.random.randint(1, 4)
        cv2.line(damaged_u8, start_pt, end_pt, (20, 20, 20), thickness)
        # Optional: print(f"  -> Crack {i+1}: {start_pt} to {end_pt}, Width: {thickness}")

    # --- GROUND TRUTH CALCULATION ---
    print(f"[4] Generating Ground Truth: Comparing Baseline vs. (Varnish + Cracks)")
    gt_diff_raw = cv2.absdiff(raw_img, damaged_u8)
    gt_gray = cv2.cvtColor(gt_diff_raw, cv2.COLOR_RGB2GRAY)
    gt_blurred = cv2.GaussianBlur(gt_gray, (3, 3), 0)
    _, gt_feature_mask = cv2.threshold(gt_blurred, 10, 255, cv2.THRESH_BINARY)

    # --- ENVIRONMENTAL DISTORTION ---
    print(f"[5] Simulating Low-Light Environment: Scaling HSV Value by {lighting}")
    hsv = cv2.cvtColor(damaged_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 2] *= lighting
    distorted_scene = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    
    print(f"[6] Simulating Perspective Error: Applying Homography Tilt of {tilt}")
    if tilt > 0:
        pts1 = np.float32([[0,0],[w,0],[0,h],[w,h]])
        pts2 = np.float32([[w*tilt, h*tilt], [w*(1-tilt), h*tilt], [0,h], [w,h]])
        M = cv2.getPerspectiveTransform(pts1, pts2)
        distorted_scene = cv2.warpPerspective(distorted_scene, M, (w, h))

    # --- VISUALIZATION ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    axes[0].imshow(raw_img); axes[0].set_title("1. Baseline Artwork"); axes[0].axis('off')
    axes[1].imshow(distorted_scene); axes[1].set_title(f"2. Distorted (V:{varnish}, L:{lighting}, T:{tilt})"); axes[1].axis('off')
    axes[2].imshow(gt_feature_mask, cmap='gray'); axes[2].set_title("3. Ground Truth Damage Mask"); axes[2].axis('off')
    plt.tight_layout(); plt.show()

    print("[SUCCESS] Synthesis Complete. Returning Baseline, Distorted, and Mask.")
    return raw_img, distorted_scene, gt_feature_mask
