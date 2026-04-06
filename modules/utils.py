import cv2
import numpy as np
import matplotlib.pyplot as plt

def extract_artwork_roi(img, is_baseline=False):
    h, w = img.shape[:2]
    if is_baseline: return img, (0, 0, w, h)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edged = cv2.Canny(cv2.bilateralFilter(gray, 9, 75, 75), 50, 150)
    cnts, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return img, (0,0,w,h)
    c = max(cnts, key=cv2.contourArea)
    x, y, cw, ch = cv2.boundingRect(c)
    return img[y:y+ch, x:x+cw], (x,y,cw,ch)


def plot_damage_overlay(base, s_data, s_mask, alpha=0.6):
    h, w = base.shape[:2]
    mask_res = cv2.resize(s_mask, (w, h))
    data_res = cv2.resize(s_data, (w, h))
    overlay = base.copy().astype(np.float32)
    idx = mask_res > 0
    overlay[idx] = (1-alpha)*base[idx] + (alpha)*data_res[idx]
    plt.figure(figsize=(10,10))
    plt.imshow(np.clip(overlay, 0, 255).astype(np.uint8))
    plt.title("Original Artwork with Detected Damage Regions")
    plt.axis('off'); plt.show()
