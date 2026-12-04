"""Traditional Machine Learning models and dense quadrant pixel inference."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from tqdm import tqdm
from xgboost import XGBClassifier

from src.data.features import FEATURE_NAMES, extract_pixel_features
from src.data.taxonomy import rgb_mask_to_id
from src.evaluation.metrics import SegmentationEvaluator


def build_ml_model(model_key: str, params: Dict[str, Any], seed: int = 42, use_gpu: bool = False):
    """Instantiate a scikit-learn / XGBoost pipeline with StandardScaler."""
    if model_key == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 120),
            max_depth=params.get("max_depth", 20),
            min_samples_leaf=params.get("min_samples_leaf", 8),
            max_features=params.get("max_features", "sqrt"),
            n_jobs=-1,
            random_state=seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    if model_key == "xgboost":
        device = "cuda" if use_gpu else "cpu"
        clf = XGBClassifier(
            n_estimators=params.get("n_estimators", 350),
            max_depth=params.get("max_depth", 8),
            learning_rate=params.get("learning_rate", 0.08),
            subsample=params.get("subsample", 0.8),
            colsample_bytree=params.get("colsample_bytree", 0.8),
            tree_method="hist",
            device=device,
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
        return Pipeline([("scaler", StandardScaler()), ("clf", clf)])

    if model_key == "svm_nystrom":
        gamma_val = params.get("gamma", None)
        if isinstance(gamma_val, str):
            # After StandardScaler (unit variance), Nystroem gamma=None (1/n_features) equals 'scale'
            gamma_val = None
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "nystroem",
                    Nystroem(
                        kernel="rbf",
                        gamma=gamma_val,
                        n_components=params.get("n_components", 256),
                        random_state=seed,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=params.get("C", 1.5),
                        max_iter=params.get("max_iter", 500),
                        n_jobs=-1,
                        random_state=seed,
                    ),
                ),
            ]
        )

    if model_key == "svm_exact":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=params.get("C", 3.0),
                        gamma=params.get("gamma", "scale"),
                        random_state=seed,
                    ),
                ),
            ]
        )

    raise ValueError(f"Unknown Traditional ML model_key: {model_key}")


def count_ml_model_complexity(model: Pipeline, ckpt_path: Path) -> Dict[str, Any]:
    """Estimate effective parameters / leaf nodes and serialized checkpoint size in MB."""
    clf = model.named_steps["clf"]
    n_params = 0
    if isinstance(clf, RandomForestClassifier):
        n_params = int(sum(est.tree_.node_count for est in clf.estimators_))
    elif isinstance(clf, XGBClassifier):
        booster = clf.get_booster()
        n_params = int(sum(len(tree.splitlines()) for tree in booster.get_dump()))
    elif isinstance(clf, LogisticRegression):
        n_params = int(clf.coef_.size + clf.intercept_.size)
        if "nystroem" in model.named_steps:
            n_params += int(model.named_steps["nystroem"].components_.size)
    elif isinstance(clf, SVC):
        n_params = int(clf.support_vectors_.size + clf.dual_coef_.size + clf.intercept_.size)

    size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0) if ckpt_path.exists() else 0.0
    return {"num_params": n_params, "model_size_mb": round(size_mb, 3)}


def get_feature_importance_df(model: Pipeline) -> Optional[pd.DataFrame]:
    """Extract normalized feature importances for tree-based pipelines."""
    clf = model.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return None
    imp = np.asarray(clf.feature_importances_, dtype=np.float64)
    return (
        pd.DataFrame({"feature": FEATURE_NAMES, "importance": imp})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def predict_full_image_dense(
    model: Pipeline,
    image_rgb: np.ndarray,
    block_size: int = 1224,
    halo: int = 16,
    chunk_rows: Optional[int] = None,
    eval_stride: int = 1,
) -> np.ndarray:
    """Produce a dense (H, W) uint8 prediction map using haloed blocks to bound RAM.

    When eval_stride > 1, full-resolution features are extracted at 1x1 scale,
    predicted on the strided subgrid, and nearest-upsampled back to (H, W).
    """
    h, w = image_rgb.shape[:2]
    pred_map = np.zeros((h, w), dtype=np.uint8)

    if chunk_rows is None:
        # Nystrom computes an (N, n_components) float64 kernel matrix; bound chunk size for RAM
        chunk_rows = 150_000 if "nystroem" in model.named_steps else 1_500_000

    for y0 in range(0, h, block_size):
        y1 = min(y0 + block_size, h)
        hy0 = max(0, y0 - halo)
        hy1 = min(h, y1 + halo)
        for x0 in range(0, w, block_size):
            x1 = min(x0 + block_size, w)
            hx0 = max(0, x0 - halo)
            hx1 = min(w, x1 + halo)

            sub_rgb = image_rgb[hy0:hy1, hx0:hx1]
            sub_feats = extract_pixel_features(sub_rgb)

            # Crop back to exact non-overlapping block region
            iy0, iy1 = y0 - hy0, y1 - hy0
            ix0, ix1 = x0 - hx0, x1 - hx0
            block_grid = sub_feats[iy0:iy1, ix0:ix1]
            bh, bw = y1 - y0, x1 - x0

            if eval_stride > 1:
                block_grid = block_grid[::eval_stride, ::eval_stride]
            sh, sw = block_grid.shape[:2]
            block_feats = block_grid.reshape(-1, len(FEATURE_NAMES))

            preds = np.empty(block_feats.shape[0], dtype=np.uint8)
            for s in range(0, block_feats.shape[0], chunk_rows):
                e = min(s + chunk_rows, block_feats.shape[0])
                preds[s:e] = model.predict(block_feats[s:e]).astype(np.uint8)

            block_pred = preds.reshape(sh, sw)
            if eval_stride > 1:
                block_pred = cv2.resize(block_pred, (bw, bh), interpolation=cv2.INTER_NEAREST)

            pred_map[y0:y1, x0:x1] = block_pred

    return pred_map


def verify_stride_equivalence(
    model: Pipeline,
    splits_df: pd.DataFrame,
    dataset_root: str | Path,
    eval_stride: int = 2,
    n_tiles: int = 5,
    split_name: str = "val",
) -> Dict[str, float]:
    """Compare stride=1 vs eval_stride mIoU on a small tile subset to document trade-off."""
    sub_df = splits_df[splits_df["split"] == split_name].head(n_tiles)
    root = Path(dataset_root)
    ev1, evs = SegmentationEvaluator(), SegmentationEvaluator()

    for _, row in sub_df.iterrows():
        sat_rgb = cv2.cvtColor(cv2.imread(str(root / row["sat_image_path"])), cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(cv2.imread(str(root / row["mask_path"])), cv2.COLOR_BGR2RGB)
        gt_id = rgb_mask_to_id(mask_rgb, strict=True)
        ev1.update(predict_full_image_dense(model, sat_rgb, eval_stride=1), gt_id)
        evs.update(predict_full_image_dense(model, sat_rgb, eval_stride=eval_stride), gt_id)

    m1 = ev1.compute()["miou_6cls"]
    ms = evs.compute()["miou_6cls"]
    return {
        "n_tiles": int(len(sub_df)),
        "miou_stride1": round(float(m1), 5),
        f"miou_stride{eval_stride}": round(float(ms), 5),
        "abs_diff": round(abs(float(m1) - float(ms)), 5),
    }


def evaluate_ml_on_probe(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    chunk_rows: int = 100_000,
) -> Dict[str, Any]:
    """Evaluate an ML pipeline on a pre-extracted stratified pixel feature matrix."""
    preds = np.empty(len(y), dtype=np.int64)
    for s in range(0, len(y), chunk_rows):
        e = min(s + chunk_rows, len(y))
        preds[s:e] = model.predict(X[s:e]).astype(np.int64)
    evaluator = SegmentationEvaluator()
    evaluator.update(preds, y.astype(np.int64))
    return evaluator.compute()


def evaluate_ml_on_split(
    model: Pipeline,
    splits_df: pd.DataFrame,
    split_name: str,
    dataset_root: str | Path,
    sample_save_dir: Optional[Path] = None,
    sample_image_ids: Optional[List[int]] = None,
    eval_stride: int = 1,
) -> Tuple[Dict[str, Any], float]:
    """Evaluate a pixel-wise ML model densely on every full tile in a split."""
    sub_df = splits_df[splits_df["split"] == split_name].reset_index(drop=True)
    root = Path(dataset_root)
    evaluator = SegmentationEvaluator()
    sample_id_set = set(sample_image_ids or [])

    from src.evaluation.registry import save_prediction_overlay

    t0 = time.perf_counter()
    for _, row in tqdm(sub_df.iterrows(), total=len(sub_df), desc=f"Dense eval ({split_name}, stride={eval_stride})"):
        image_id = int(row["image_id"])
        sat_rgb = cv2.cvtColor(cv2.imread(str(root / row["sat_image_path"])), cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.cvtColor(cv2.imread(str(root / row["mask_path"])), cv2.COLOR_BGR2RGB)
        gt_id = rgb_mask_to_id(mask_rgb, strict=True)

        pred_id = predict_full_image_dense(model, sat_rgb, eval_stride=eval_stride)
        evaluator.update(pred_id, gt_id)

        if sample_save_dir is not None and image_id in sample_id_set:
            save_prediction_overlay(
                sat_rgb,
                gt_id,
                pred_id,
                out_path=sample_save_dir / f"tile_{image_id}.png",
                title=f"Tile {image_id} ({split_name})",
            )

    elapsed = time.perf_counter() - t0
    sec_per_tile = elapsed / max(len(sub_df), 1)
    return evaluator.compute(), sec_per_tile


def save_ml_model(model: Pipeline, out_path: str | Path) -> Path:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return path


def load_ml_model(model_path: str | Path) -> Pipeline:
    return joblib.load(model_path)
