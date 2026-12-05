# Experiment Log & Registry

> **Naming Convention:** `<group>_<id>_<arch>_<backbone>_seed<seed>`  
> Example: `dl_03_deeplabv3plus_resnet50_seed42`

All automated runs append structured metrics to `outputs/metrics/experiment_registry.csv`. This log records high-level human observations, Kaggle session notes, and decisions across experiments.

| Exp ID | Group | Architecture & Backbone | Status | Val mIoU (6-cls) | Test mIoU (6-cls) | Test mIoU (5-cls) | Test Macro F1 | Train Time | Kaggle Hardware | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ml_01_rf_30feat_seed42` | A (ML) | RandomForest (`30-dim`) | Done | `0.4051` | `0.3369` | `0.3790` | `0.4904` | `67.53s` | Kaggle CPU | Full `1×1` dense eval (`27.21 s/tile`); `OA=0.5154` |
| `ml_02_xgb_30feat_seed42` | A (ML) | XGBoost-Hist (`30-dim`) | Done | `0.4236` | `0.3566` | `0.4007` | `0.5118` | `14.46s` | Kaggle GPU | Full `1×1` dense eval (`12.91 s/tile`); `OA=0.5403` |
| `ml_03_svm_nystrom_30feat_seed42` | A (ML) | SVM-RBF-Nyström (`30-dim`) | Done | `0.3837` | `0.3047` | `0.3428` | `0.4554` | `116.50s` | Kaggle CPU | `n_components=256`, `stride=2` (`13.46 s/tile`); `OA=0.5003` |
| `dl_03_deeplabv3plus_resnet50_seed42` | B (CNN) | DeepLabV3+ (`resnet50`) | Done | `0.7385` | `0.7396` | `0.7965` | `0.8425` | `17506.4s` (291.8m) | Kaggle 1×GPU | Best epoch 26 (early stop 34); `OA=0.8837`, `5-cls F1=0.8858`, `0.67 s/tile` |
| `dl_02_unet_resnet50_seed42` | B (CNN) | U-Net (`resnet50`) | Done | `0.7270` | `0.7201` | `0.7828` | `0.8271` | `19060.5s` (317.7m) | Kaggle 1×GPU | Best epoch 22 (early stop 30); `OA=0.8763`, `5-cls F1=0.8768`, `0.69 s/tile` |
| `dl_01_fcn_resnet50_seed42` | B (CNN) | FCN-ResNet50 (`resnet50`) | Partial (3 ep) | `0.6537` *(patch)* | — | — | — | `2947.6s` (3 ep) | Kaggle 1×GPU | Stopped at epoch 3 (~16.3 min/ep due to dilated `output_stride=8`); test eval pending |
| `tr_01_segformer_mitb2_seed42` | C (ViT) | SegFormer (`nvidia/mit-b2`) | Ready | — | — | — | — | — | Kaggle 2×T4 | `batch_size=16` (`8+8`), `lr=6e-5`, AMP |
| `tr_02_swin_upernet_tiny_seed42` | C (ViT) | Swin-UPerNet (`swin-tiny`) | Ready | — | — | — | — | — | Kaggle 2×T4 | `batch_size=16` (`8+8`), `lr=6e-5`, AMP |
| `dl_01_fcn` | B (CNN) | FCN-ResNet50 | Planned | — | — | — | — | — | Kaggle T4/P100 | ImageNet backbone, CE+Dice, AMP |
| `dl_02_unet` | B (CNN) | U-Net (`resnet50`) | Planned | — | — | — | — | — | Kaggle T4/P100 | ImageNet backbone, CE+Dice, AMP |
| `dl_03_deeplabv3p` | B (CNN) | DeepLabV3+ (`resnet50`) | Planned | — | — | — | — | — | Kaggle T4/P100 | Mandatory model; upgraded from `balraj98` |
| `tr_01_segformer` | C (ViT) | SegFormer (`mit-b2`) | Planned | — | — | — | — | — | Kaggle T4/P100 | Priority 1 Transformer; ImageNet `mit-b2` |
| `tr_02_swin_upernet` | C (ViT) | Swin-UPerNet (`swin-tiny`) | Planned | — | — | — | — | — | Kaggle T4/P100 | Priority 2 Transformer; ImageNet `swin-tiny` |

---

## Decision & Audit Trail
* **2026-12-04 (Phase 1 Audit):** Verified 803 labeled `train` images (`2448×2448`), 171 unlabeled `valid`, 172 unlabeled `test`. Confirmed 0 corrupted files, 0 duplicates, and exact 7-color PNG masks. Audited `balraj98` DeepLabV3+ notebook and identified deprecated `smp.utils`, `sigmoid` vs `softmax`/logits mismatch, single 90/10 split leakage, and `1024×1024` CenterCrop evaluation bias.
* **2026-12-04 (Phase 2 Design):** Adopted **Option B** class mapping (6 valid DeepGlobe classes + `unknown=255` ignore index, reporting both 6-class benchmark and 5-class synopsis subset metrics), Kaggle-first execution, and stratified `70/15/15` (`562/120/121`) tile-level splitting with `512×512` stride-484 grid tiling.
* **2026-12-04 (Phase 3 Verified):** Executed `01_dataset_exploration_and_prep.ipynb` on Kaggle. Generated frozen [deepglobe_splits.csv](file:///d:/CODING/github/LULC/data/splits/deepglobe_splits.csv) (`562 train / 120 val / 121 test`, zero `image_id` overlap, max class-share drift `1.3258%` across splits) and train-only smoothed inverse-sqrt [class_weights.json](file:///d:/CODING/github/LULC/data/splits/class_weights.json) (`Urban: 0.9534, Agriculture: 0.4027, Rangeland: 1.0564, Forest: 0.9180, Water: 1.6244, Barren Land: 1.0451`).
* **2026-12-04 (Phase 4 Verified):** Completed Group A (`ML-01..03`) across all `724,914,495` valid pixels of the `121` test tiles. **XGBoost-Hist** led Group A (`Test mIoU 6-cls = 0.3566`, `5-cls = 0.4007`, `Macro F1 = 0.5118`, `OA = 0.5403`), ahead of **Random Forest** (`0.3369` / `0.3790`) and **Nyström RBF-SVM** (`0.3047` / `0.3428`). Top predictive features for both RF & XGBoost were multi-scale spatial/texture descriptors (`Sobel_3.0`, `Gray_gauss_4.0`, `LocalStd_11x11`, `a_gauss_4.0`, `b_gauss_4.0`). Empirical SVM probe (`60k` exact RBF-SVM): `fit=186.57s`, `180k val infer=660.68s`, `val_mIoU=0.3920` (confirming exact RBF-SVM would take >700 hours on 725M test pixels, validating Nyström approximation).
* **2026-12-05 (Phase 5 DL-03 Verified & Phase 6 Ready):** `DeepLabV3+ (ResNet50)` achieved **`Test OA = 88.37%`**, **`Test mIoU (6-cls) = 0.7396`**, **`Test mIoU (5-cls) = 0.7965`**, and **`Macro F1 = 0.8425` (`5-cls = 0.8858`)** at `0.669 s/tile` — a **+0.3830 mIoU** gain over Group A's best model (`XGBoost 0.3566`), with massive gains on `Water` (`0.8208`), `Forest` (`0.7926`), `Urban` (`0.7896`), `Barren Land` (`0.7130`), and `Rangeland` (`0.4552`). Upgraded `engine.py` & `dataset.py` with `nn.DataParallel` + `persistent_workers` to utilize Kaggle `2× T4` GPUs for Phase 6 (`SegFormer` & `Swin-UPerNet`).
* **2026-12-05 (Phase 5 DL-02 Verified & DL-01 Partial):** `U-Net (ResNet50)` completed 30 epochs (best epoch 22, `5.29 hrs` on 1 GPU) achieving **`Test OA = 87.63%`**, **`Test mIoU (6-cls) = 0.7201`**, **`Test mIoU (5-cls) = 0.7828`**, and **`Macro F1 = 0.8271` (`5-cls = 0.8768`)** at `0.689 s/tile`. Under identical `ResNet50` backbones, `DeepLabV3+` outperformed `U-Net` by `+0.0195` mIoU (driven by ASPP gains on `Rangeland`: `0.4552` vs `0.4069` and `Barren Land`: `0.7130` vs `0.6781`) while using fewer parameters (`26.7M` vs `32.5M`). `FCN-ResNet50` was stopped after 3 epochs (`val_mIoU = 0.6537`, `val_OA = 0.8455`, ~16.3 min/epoch on 1 GPU due to dilated `output_stride=8` convolutions); no `test_metrics.json` yet.
