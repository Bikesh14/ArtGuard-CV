import cv2

from modules.synthesis import synthesize_artwork_damage
from modules.processing import align_images_multi_approach
from modules.detection import (
    compare_artworks, 
    compare_artworks_gradient_zscore, 
    compare_artworks_fractal_texture
)
from modules.utils import extract_artwork_roi, plot_damage_overlay

def run_pipeline_detect_changes(image_path, manual_mode=False):

    if manual_mode:
        baseline_raw = cv2.cvtColor(cv2.imread("ref.jpg"), cv2.COLOR_BGR2RGB)
        distorted_scene = cv2.cvtColor(cv2.imread("mod.jpg"), cv2.COLOR_BGR2RGB)
        gt_mask = None
    else:
        baseline_raw, distorted_scene, gt_mask = synthesize_artwork_damage(image_path)

    # Geometric Alignment
    base_roi, _ = extract_artwork_roi(baseline_raw, is_baseline=True)
    aligned = align_images_multi_approach(base_roi, distorted_scene)

    if aligned is not None:
            print("\n" + "="*50)
            print("EVALUATION: TESTING MULTIPLE DETECTION LOGICS")
            print("="*50)

            # --- APPROACH 1: Gradient-Zscore ---
            print("\n[1/3] Trying with Approach: Gradient-Zscore (Feature-Based)")
            h_grad, m_grad = compare_artworks_gradient_zscore(base_roi, distorted_scene, aligned, gt_mask=gt_mask)
            plot_damage_overlay(base_roi, h_grad, m_grad)

            # --- APPROACH 2: Fractal-Texture Analysis ---
            print("\n[2/3] Trying with Approach: Fractal-Texture (Surface Roughness)")
            h_frac, m_frac = compare_artworks_fractal_texture(base_roi, distorted_scene, aligned, gt_mask=gt_mask)
            plot_damage_overlay(base_roi, h_frac, m_frac)

            # --- APPROACH 3: Baseline SSIM + Triangle ---
            print("\n[3/3] Trying with Approach: SSIM (Structural/Triangle)")
            h_base, m_base = compare_artworks(base_roi, distorted_scene, aligned, gt_mask=gt_mask)
            plot_damage_overlay(base_roi, h_base, m_base)

            print("\n" + "="*50)
            print("EVALUATION COMPLETE: Compare IoU Metrics Above")
            print("="*50)
    else:
            print("\n[ERROR] Alignment Failed.")

if __name__ == "__main__":
    path = "data/anders-zorn_home-tunes-1920.jpg"
    run_pipeline_detect_changes(path)