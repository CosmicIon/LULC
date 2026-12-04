"""30-dimensional multi-spectral, spatial, and texture pixel feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.data.taxonomy import CLASS_NAMES, NUM_CLASSES, rgb_mask_to_id

FEATURE_NAMES: List[str] = [
    # Color spaces (9)
    "R", "G", "B",
    "H", "S", "V",
    "L_lab", "a_lab", "b_lab",
    # Spectral indices (5)
    "ExG", "GLI", "NGRDI", "BRI", "Brightness",
    # Multi-scale spatial & edge context (10)
    "Gray_gauss_1.5", "a_gauss_1.5", "b_gauss_1.5",
    "Gray_gauss_4.0", "a_gauss_4.0", "b_gauss_4.0",
    "Sobel_1.0", "Sobel_3.0", "Laplacian_2.0", "LocalRange_7x7",
    # Local texture & oriented Gabor responses (6)
    "LocalStd_5x5", "LocalStd_11x11",
    "Gabor_0", "Gabor_45", "Gabor_90", "Gabor_135",
]

# Prebuild oriented Gabor kernels once
_GABOR_KERNELS = [
    cv2.getGaborKernel((11, 11), sigma=3.0, theta=theta, lambd=6.0, gamma=0.5, psi=0, ktype=cv2.CV_32F)
    for theta in (0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0)
]
_RANGE_KERNEL = np.ones((7, 7), dtype=np.uint8)


def extract_pixel_features(image_rgb: np.ndarray) -> np.ndarray:
    """Extract (H, W, 30) float32 spectral, spatial, and texture features from RGB uint8 image."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB image (H, W, 3), got {image_rgb.shape}")

    rgb_f = image_rgb.astype(np.float32) / 255.0
    r = rgb_f[:, :, 0]
    g = rgb_f[:, :, 1]
    b = rgb_f[:, :, 2]

    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    h_ch = hsv[:, :, 0] / 179.0
    s_ch = hsv[:, :, 1] / 255.0
    v_ch = hsv[:, :, 2] / 255.0

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0] / 255.0
    a_ch = lab[:, :, 1] / 255.0
    b_ch = lab[:, :, 2] / 255.0

    eps = 1e-6
    exg = 2.0 * g - r - b
    gli = (2.0 * g - r - b) / (2.0 * g + r + b + eps)
    ngrdi = (g - r) / (g + r + eps)
    bri = (b - r) / (b + r + eps)
    brightness = (r + g + b) / 3.0

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    # Multi-scale Gaussian smoothing
    gray_g1 = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
    a_g1 = cv2.GaussianBlur(a_ch, (0, 0), sigmaX=1.5)
    b_g1 = cv2.GaussianBlur(b_ch, (0, 0), sigmaX=1.5)

    gray_g4 = cv2.GaussianBlur(gray, (0, 0), sigmaX=4.0)
    a_g4 = cv2.GaussianBlur(a_ch, (0, 0), sigmaX=4.0)
    b_g4 = cv2.GaussianBlur(b_ch, (0, 0), sigmaX=4.0)

    # Edge magnitude at two scales + Laplacian + local range
    sx1 = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy1 = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_1 = np.hypot(sx1, sy1)

    gray_g3 = cv2.GaussianBlur(gray, (0, 0), sigmaX=3.0)
    sx3 = cv2.Sobel(gray_g3, cv2.CV_32F, 1, 0, ksize=5)
    sy3 = cv2.Sobel(gray_g3, cv2.CV_32F, 0, 1, ksize=5)
    sobel_3 = np.hypot(sx3, sy3)

    gray_g2 = cv2.GaussianBlur(gray, (0, 0), sigmaX=2.0)
    lap_2 = np.abs(cv2.Laplacian(gray_g2, cv2.CV_32F, ksize=3))

    local_range = cv2.dilate(gray, _RANGE_KERNEL) - cv2.erode(gray, _RANGE_KERNEL)

    # Fast O(1) local standard deviation via boxFilter
    gray_sq = gray * gray
    m5 = cv2.boxFilter(gray, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REFLECT_101)
    m5_sq = cv2.boxFilter(gray_sq, cv2.CV_32F, (5, 5), borderType=cv2.BORDER_REFLECT_101)
    std_5 = np.sqrt(np.maximum(0.0, m5_sq - m5 * m5))

    m11 = cv2.boxFilter(gray, cv2.CV_32F, (11, 11), borderType=cv2.BORDER_REFLECT_101)
    m11_sq = cv2.boxFilter(gray_sq, cv2.CV_32F, (11, 11), borderType=cv2.BORDER_REFLECT_101)
    std_11 = np.sqrt(np.maximum(0.0, m11_sq - m11 * m11))

    gabor_feats = [
        np.abs(cv2.filter2D(gray, cv2.CV_32F, kern, borderType=cv2.BORDER_REFLECT_101))
        for kern in _GABOR_KERNELS
    ]

    feats = np.stack(
        [
            r, g, b,
            h_ch, s_ch, v_ch,
            l_ch, a_ch, b_ch,
            exg, gli, ngrdi, bri, brightness,
            gray_g1, a_g1, b_g1,
            gray_g4, a_g4, b_g4,
            sobel_1, sobel_3, lap_2, local_range,
            std_5, std_11,
            *gabor_feats,
        ],
        axis=-1,
    ).astype(np.float32)

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


def sample_stratified_pixels(
    splits_df: pd.DataFrame,
    split_name: str,
    dataset_root: str | Path,
    samples_per_class: int = 50000,
    seed: int = 42,
    border_margin: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a balanced set of (X, y) pixel features strictly from one split.

    Allocates per-tile quotas proportional to each tile's pixel count for each class
    so every tile containing a class contributes proportionally in a single pass.
    """
    sub_df = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
    if sub_df.empty:
        raise ValueError(f"No rows found for split='{split_name}'")

    rng = np.random.default_rng(seed)
    root = Path(dataset_root)

    # Precompute exact per-tile sampling quotas for each class
    quotas = np.zeros((len(sub_df), NUM_CLASSES), dtype=np.int64)
    for cid, cname in enumerate(CLASS_NAMES):
        col = f"px_{cname.lower().replace(' ', '_')}"
        counts = sub_df[col].to_numpy(dtype=np.float64)
        total = counts.sum()
        if total <= 0:
            raise ValueError(f"Class '{cname}' has 0 pixels in split '{split_name}'")
        raw = counts / total * samples_per_class
        base = np.floor(raw).astype(np.int64)
        rem = samples_per_class - int(base.sum())
        if rem > 0:
            order = np.argsort(-(raw - base))
            base[order[:rem]] += 1
        quotas[:, cid] = base

    x_chunks: List[np.ndarray] = []
    y_chunks: List[np.ndarray] = []

    for tile_idx, row in tqdm(
        sub_df.iterrows(),
        total=len(sub_df),
        desc=f"Sampling {split_name} pixels",
    ):
        tile_quotas = quotas[tile_idx]
        if tile_quotas.sum() == 0:
            continue

        sat_bgr = cv2.imread(str(root / row["sat_image_path"]), cv2.IMREAD_COLOR)
        mask_bgr = cv2.imread(str(root / row["mask_path"]), cv2.IMREAD_COLOR)
        if sat_bgr is None or mask_bgr is None:
            raise IOError(f"Failed to read image/mask for image_id={row['image_id']}")

        sat_rgb = cv2.cvtColor(sat_bgr, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(mask_bgr, cv2.COLOR_BGR2RGB)
        mask_id = rgb_mask_to_id(mask_rgb, strict=True)

        feats = extract_pixel_features(sat_rgb)
        h, w = mask_id.shape
        # Restrict sampling away from outer border_margin to avoid filter reflection artifacts
        interior = np.zeros((h, w), dtype=bool)
        interior[border_margin : h - border_margin, border_margin : w - border_margin] = True

        for cid in range(NUM_CLASSES):
            q = int(tile_quotas[cid])
            if q <= 0:
                continue
            ys, xs = np.where((mask_id == cid) & interior)
            if len(ys) < q:
                # Fallback to entire tile if class only appears near border
                ys, xs = np.where(mask_id == cid)
            if len(ys) == 0:
                continue
            replace = len(ys) < q
            chosen = rng.choice(len(ys), size=q, replace=replace)
            x_chunks.append(feats[ys[chosen], xs[chosen]])
            y_chunks.append(np.full(q, cid, dtype=np.int64))

    X = np.vstack(x_chunks).astype(np.float32)
    y = np.concatenate(y_chunks).astype(np.int64)

    perm = rng.permutation(len(y))
    return X[perm], y[perm]
