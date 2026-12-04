# Experiment Log & Registry

> **Naming Convention:** `<group>_<id>_<arch>_<backbone>_seed<seed>`  
> Example: `dl_03_deeplabv3plus_resnet50_seed42`

All automated runs append structured metrics to `outputs/metrics/experiment_registry.csv`. This log records high-level human observations, Kaggle session notes, and decisions across experiments.

| Exp ID | Group | Architecture & Backbone | Status | Val mIoU (6-cls) | Test mIoU (6-cls) | Test mIoU (5-cls) | Test Macro F1 | Train Time | Kaggle Hardware | Notes |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ml_01_rf` | A (ML) | Random Forest (`n=200`) | Planned | — | — | — | — | — | Kaggle CPU | 30-dim spectral/spatial/texture features |
| `ml_02_xgb` | A (ML) | XGBoost (`hist`, GPU) | Planned | — | — | — | — | — | Kaggle GPU | 30-dim spectral/spatial/texture features |
| `ml_03_svm` | A (ML) | SVM (RBF / Nyström) | Planned | — | — | — | — | — | Kaggle CPU | 60k exact RBF + 300k Nyström comparison |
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
