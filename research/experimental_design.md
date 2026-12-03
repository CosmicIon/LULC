# Phase 2: Experimental Design Document

**Project:** Impact of Urbanization on Land Use Land Cover Change Using Machine Learning, Remote Sensing and GIS Techniques  
**Stage:** Stage 1 — DeepGlobe LULC Semantic Segmentation Model Comparison  
**Target Compute Environment:** Kaggle Notebooks (Primary: GPU T4/P100) with Google Colab fallback  
**Random Seed:** `42` (fixed globally for splitting, Python, NumPy, PyTorch, CUDA)

---

## 1. Research Goal & Fair Comparison Principles

To evaluate three distinct modeling paradigms on identical data partitions, class definitions, and pixel-level segmentation metrics:
* **Group A:** Traditional Machine Learning (pixel-wise classification via engineered spectral/spatial/texture features)
* **Group B:** CNN-Based Semantic Segmentation (`FCN`, `U-Net`, `DeepLabV3+`)
* **Group C:** Transformer-Based Semantic Segmentation (`SegFormer`, `Swin-UPerNet`)

### Non-Negotiable Fairness Guarantees
1. **Zero Data Leakage:** All splits are constructed strictly at the `2448 × 2448` `image_id` level *before* any patch extraction or pixel sampling. Patches from the same tile never cross split boundaries.
2. **Test Set Isolation:** Hyperparameter tuning, learning-rate schedules, early stopping, and best-checkpoint selection use the **Validation** set only. The **Test** set is evaluated **once** per finalized model.
3. **Full-Image Evaluation:** Unlike the `balraj98` reference notebook (which center-cropped `1024 × 1024`, discarding 82.5% of image area), all models are evaluated across **100% of pixels** in the `2448 × 2448` validation and test images via overlapping sliding-window inference (DL/Transformers) or dense tiled pixel inference (Traditional ML).
4. **Global Confusion Matrix Aggregation:** Metrics (mIoU, per-class IoU, Macro F1, Dice, OA) are accumulated over the global `6 × 6` test confusion matrix across all 121 test images — preventing empty-class bias in per-image averaging.

---

## 2. Dataset Partitioning & Tiling Strategy

### 2.1 Tile-Level Stratified 3-Way Split (Seed = `42`)
Because DeepGlobe's official `valid/` (171) and `test/` (172) sets have no ground-truth masks, the **803 labeled `train/` tiles** are partitioned as:

| Split | Ratio | Tile Count (`image_id`) | Role |
| :--- | :---: | :---: | :--- |
| **Train** | ~70% | **562** | Model training, pixel sampling (ML), augmentation |
| **Validation** | ~15% | **120** | Checkpoint selection, early stopping, hyperparameter tuning |
| **Test** | ~15% | **121** | Final held-out comparative evaluation (untouched during training) |

**Stratification Method:** Each `image_id` is characterized by its dominant valid class and binary presence flags for minority/localized classes (`has_water`, `has_forest`). Stratified splitting guarantees that Train, Val, and Test preserve matching class pixel ratios (specifically keeping `Water ~3.3%` and `Forest ~11.2%` balanced across splits). The exact mapping is saved in `data/splits/deepglobe_splits.csv` and tracked in Git.

### 2.2 `512 × 512` Deterministic Grid Tiling
Each `2448 × 2448` image is decomposed into a **5 × 5 grid of `512 × 512` patches** using stride **`484`**:
$$(5 - 1) \times 484 + 512 = 1936 + 512 = 2448$$
* **Exact coverage:** Covers 100% of every `2448 × 2448` image with zero border padding and minimal 28 px overlap between adjacent patches.
* **Dataset patch counts:**
  * Train: `562 × 25 = 14,050` patches (`512 × 512`)
  * Validation: `120 × 25 = 3,000` patches (or full-tile sliding-window evaluation)
  * Test: `121 × 25 = 3,025` patches (merged via probability averaging on full `2448 × 2448` tiles)
* **Storage Efficiency:** On Kaggle, pre-cached tiles save as quality-95 JPEGs + single-channel `uint8` PNG masks (~1.5 GB total), eliminating per-epoch `2448 × 2448` JPEG decoding overhead and keeping disk well below Kaggle's 20 GB limit.

---

## 3. Preprocessing & Augmentation Policy

### 3.1 Deep Learning & Transformers (Groups B & C)
* **Input Normalization:** RGB scaled to `[0, 1]`, standardized with ImageNet channel statistics `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]` (consistent with pretrained `ResNet50`, `MiT-B2`, and `Swin-Tiny` encoders).
* **Training Augmentations (Albumentations 2.x compatible):**
  * `HorizontalFlip(p=0.5)`
  * `VerticalFlip(p=0.5)`
  * `RandomRotate90(p=0.5)` (valid dihedral symmetries for nadir satellite imagery)
  * `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.4)` (simulates illumination/atmospheric variation)
* **Validation / Test Transforms:** Normalization only — **no geometric/color augmentation** (optional TTA ablation documented separately if performed, not mixed into primary fair table).

### 3.2 Traditional ML Feature Pipeline (Group A)
For every pixel $(y, x)$ in an image, extract a **30-dimensional multi-spectral, spatial, and texture feature vector**:
1. **Color Spaces (9 features):** Normalized `R, G, B`; `H, S, V` (HSV); `L*, a*, b*` (CIE LAB — strong separation of vegetation vs. soil/urban).
2. **Spectral Ratios / Indices (5 features):**
   * Excess Green: $\text{ExG} = 2G - R - B$
   * Green Leaf Index: $\text{GLI} = (2G - R - B)/(2G + R + B + \epsilon)$
   * Normalized Green-Red Difference Index: $\text{NGRDI} = (G - R)/(G + R + \epsilon)$
   * Blue-Red Ratio Index: $\text{BRI} = (B - R)/(B + R + \epsilon)$ (aids `Water` separation)
   * Intensity / Brightness: $(R + G + B) / 3$
3. **Multi-Scale Spatial Context & Edges (10 features):**
   * Gaussian-smoothed grayscale intensity and `a*`, `b*` channels at $\sigma \in \{1.5, 4.0\}$ (6 features)
   * Sobel gradient magnitude at $\sigma \in \{1.0, 3.0\}$ and Laplacian at $\sigma = 2.0$ (3 features)
   * Local range/contrast filter (`max - min` in `7×7` window) (1 feature)
4. **Local Texture Descriptors (6 features):**
   * Local standard deviation of grayscale intensity at window sizes `5×5` and `11×11` (2 features)
   * Bank of oriented Gabor filter responses ($\theta \in \{0, \pi/4, \pi/2, 3\pi/4\}$) capturing directional urban/agricultural row textures (4 features).  
   *(Computational Note: Per-pixel `skimage.graycomatrix` across 4.8B pixels is computationally prohibitive; vectorized local std + multi-angle Gabor filters capture equivalent second-order texture orders of magnitude faster, and optional patch-level GLCM verification will be documented.)*

**Training Pixel Sampling:** Extract a stratified sample strictly from the `562` train tiles (excluding `ignore_index=255`):
* **300,000 pixels** (`50,000` per class across `0–5`) for Random Forest, XGBoost, and scalable Nyström-SVM.
* **60,000 pixels** (`10,000` per class) for exact RBF-kernel SVM (due to $O(N^2\text{–}N^3)$ kernel matrix scaling), plus an explicit comparison against Nyström-approximated RBF-SVM on all 300,000 pixels.
* Standardize features with `StandardScaler` fit **strictly on train samples** (saved with the model).

---

## 4. Selected Model Portfolio

### Group A — Traditional Machine Learning
| ID | Model | Library & Key Setup | Rationale |
| :--- | :--- | :--- | :--- |
| `ML-01` | **Random Forest** | `scikit-learn` `RandomForestClassifier(n_estimators=200, max_depth=25, n_jobs=-1, class_weight='balanced')` | Non-parametric ensemble baseline, robust to feature scaling |
| `ML-02` | **XGBoost** | `xgboost` `XGBClassifier(tree_method='hist', device='cuda', n_estimators=400, max_depth=8, lr=0.08)` | State-of-the-art gradient boosted trees; GPU-accelerated histogram binning |
| `ML-03` | **SVM (RBF / Nyström)** | `SVC(kernel='rbf', C=3.0)` on 60k balanced pixels + `Nystroem + SGDClassifier` on 300k pixels | Classic remote-sensing kernel baseline; addresses kernel scalability honestly |

### Group B — CNN Semantic Segmentation (Upgraded from Reference)
| ID | Architecture | Backbone & Pretraining | Key Architectural Mechanism |
| :--- | :--- | :--- | :--- |
| `DL-01` | **FCN** | `torchvision.models.segmentation.fcn_resnet50` (ImageNet-1k backbone) | Pure encoder + bilinear upsampling without skip connections or ASPP |
| `DL-02` | **U-Net** | `smp.Unet(encoder_name='resnet50', encoder_weights='imagenet')` | Symmetric encoder-decoder with multi-resolution skip connections |
| `DL-03` | **DeepLabV3+** *(Mandatory)* | `smp.DeepLabV3Plus(encoder_name='resnet50', encoder_weights='imagenet')` | ASPP multi-scale dilated context + low-level boundary refinement decoder |
| `DL-04` | **DeepLabV3+ (Backbone Ablation)** *(Optional)* | `smp.DeepLabV3Plus(encoder_name='resnet101' or 'efficientnet-b4')` | Quantifies effect of deeper/modern backbone under identical protocol |

**Upgrades over `balraj98` Reference Notebook:**
* Raw `6`-channel logits instead of `sigmoid` activation.
* Compound loss: `0.5 * WeightedCrossEntropyLoss(ignore_index=255) + 0.5 * MultiClassDiceLoss(ignore_index=255)` instead of binary `smp.utils.losses.DiceLoss`.
* `torch.amp.autocast('cuda')` mixed precision + `GradScaler`.
* Active `CosineAnnealingLR` with linear warmup + Early Stopping on `val_mIoU`.
* Saving `state_dict` + optimizer/scheduler/epoch metadata instead of `torch.save(model)`.

### Group C — Transformer-Based Semantic Segmentation
| ID | Architecture | Pretrained Checkpoint | Key Architectural Mechanism |
| :--- | :--- | :--- | :--- |
| `TR-01` | **SegFormer** *(Priority 1)* | `nvidia/mit-b2` (ImageNet-1k pretrained hierarchical Mix Transformer encoder + 6-class All-MLP decode head) | Overlapped patch merging, efficient sequence reduction self-attention, multi-scale MLP fusion |
| `TR-02` | **Swin-UPerNet** *(Priority 2)* | `openmmlab/upernet-swin-tiny` (ImageNet-1k pretrained Swin-Tiny backbone + UPerNet PPM/FPN head) | Shifted-window hierarchical self-attention + pyramid pooling decoder |

*Note on Pretraining Fairness:* Both Group B (`resnet50`) and Group C (`mit-b2`, `swin-tiny`) initialize encoders strictly from **ImageNet-1k** weights (avoiding ADE20K segmentation-head leakage) and train their segmentation decoders end-to-end on DeepGlobe.

---

## 5. Cloud Training Configuration & Tuning Budget (Kaggle GPU)

| Setting | Group B (CNNs) | Group C (Transformers) |
| :--- | :--- | :--- |
| **Input Resolution** | `512 × 512` | `512 × 512` |
| **Effective Batch Size** | `16` (`batch_size=8, grad_accum=2` or `16` on T4/P100) | `16` (`batch_size=8, grad_accum=2`) |
| **Precision** | FP16 AMP (`torch.amp`) | FP16 AMP (`torch.amp`) |
| **Max Epochs** | `40` (Early Stopping `patience=8` on `val_mIoU`) | `40` (Early Stopping `patience=8` on `val_mIoU`) |
| **Optimizer** | `AdamW(lr=3e-4, weight_decay=1e-4)` | `AdamW(lr=6e-5, weight_decay=1e-2)` |
| **LR Scheduler** | Linear Warmup (3 epochs) + Cosine Annealing (`eta_min=1e-6`) | Linear Warmup (3 epochs) + Cosine/Poly Decay (`eta_min=1e-6`) |
| **Selection Criterion** | Best `val_mIoU` (6-class, excluding `unknown=255`) | Best `val_mIoU` (6-class, excluding `unknown=255`) |

*Note:* If Kaggle session time approaches 9 hours or gets interrupted, every epoch saves `last_checkpoint.pth` (model + optimizer + scaler + scheduler + epoch + `best_val_mIoU` + history), allowing seamless resume from `/kaggle/working/` or a linked Kaggle Output Dataset.

---

## 6. Evaluation Metrics & Visualizations

Every model (`ML-01..03`, `DL-01..04`, `TR-01..02`) is evaluated identically on the held-out `121` full `2448 × 2448` test tiles:

1. **Overall Pixel Accuracy (OA)**
2. **Macro Precision & Per-Class Precision**
3. **Macro Recall & Per-Class Recall**
4. **Macro F1-Score** (reported for both 6-class and 5-class synopsis subset)
5. **Per-Class F1-Score**
6. **Mean Intersection over Union (mIoU)** (reported for both 6-class and 5-class synopsis subset — primary ranking metric)
7. **Per-Class IoU**
8. **Mean & Per-Class Dice Coefficient**
9. **Normalized & Raw 6×6 Confusion Matrix**
10. **Efficiency Metrics:** Training duration (min), inference latency (ms per `512×512` patch and seconds per `2448×2448` tile), total/trainable parameters, checkpoint size (MB), and peak GPU VRAM (MB via `torch.cuda.max_memory_allocated()`).

---

## 7. Experiment Management & Registry Schema

Every run produces a dedicated directory `outputs/experiments/<exp_id>/` (e.g., `dl_03_deeplabv3plus_resnet50_seed42`) containing:
* `config.json` — full resolved hyperparameters, split hash, git commit hash, package versions
* `history.csv` — epoch-by-epoch train loss, val loss, `val_mIoU`, `val_macro_f1`, LR, epoch time
* `checkpoints/best_model.pth` & `checkpoints/last_checkpoint.pth`
* `test_metrics.json` — all 9 evaluation metrics + 5-class synopsis subset metrics + compute stats
* `confusion_matrix.npy` & `confusion_matrix.png`
* `sample_predictions/` — qualitative overlays (Input | Ground Truth | Prediction | Error Map) on fixed representative test tile IDs

A master `outputs/metrics/experiment_registry.csv` aggregates one summary row per experiment so models trained in separate Kaggle sessions are compared automatically in `notebooks/07_model_comparison.ipynb`.

---

## 8. Execution Roadmap (Phases 3–9)

* **Phase 3 — Dataset Pipeline:** `src/data/` modules + `notebooks/01_dataset_exploration_and_prep.ipynb` (creates `data/splits/deepglobe_splits.csv`, validates zero leakage, caches `512×512` tiles on Kaggle, plots EDA charts).
* **Phase 4 — Traditional ML Experiments:** `notebooks/02_traditional_ml.ipynb` (RF, XGBoost, SVM + feature importance & dense test prediction maps).
* **Phase 5 — Deep Learning Experiments:** `notebooks/03_deeplabv3plus.ipynb`, `notebooks/04_unet_fcn.ipynb` (DeepLabV3+ first, then U-Net & FCN).
* **Phase 6 — Transformer Experiments:** `notebooks/05_segformer.ipynb`, `notebooks/06_swin_upernet.ipynb`.
* **Phase 7 — Comparative Synthesis:** `notebooks/07_model_comparison.ipynb` (unified tables, statistical/per-class breakdowns, efficiency vs. accuracy trade-off plots, qualitative grid).
* **Phase 8 — Research Paper Preparation:** Publication figures, LaTeX/Markdown tables, methodology & discussion drafts grounded strictly in logged results.
* **Phase 9 — Multi-Temporal Urbanization, LST & ESV (Study Area):** Separate Google Earth Engine / `geemap` / GIS pipeline for historical vs. recent urban expansion, LST, ESV, and change drivers.
