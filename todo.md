# Project Master Checklist (`todo.md`)

**Project:** Impact of Urbanization on Land Use Land Cover (LULC) Change Using Machine Learning, Remote Sensing and GIS Techniques  
**Team ID:** `MP2026CSE70` | **Platform:** Kaggle Notebooks (Primary) & Google Colab (Fallback)

---

## Phase 1 — Repository & Dataset Audit ✅
- [x] Read and analyze [Major Project Synopsisfinal.pdf](Major%20Project%20Synopsisfinal.pdf) (5 target classes, multi-temporal, LST/ESV objectives)
- [x] Audit repository structure, `.gitignore`, and Git status
- [x] Inspect downloaded DeepGlobe dataset (`metadata.csv`, `class_dict.csv`, `train/`, `valid/`, `test/`)
- [x] Verify image/mask correspondence, dimensions (`2448×2448`), file integrity, and zero duplicates
- [x] Scan all 803 training masks (`4,812,141,312` pixels) for exact RGB class distribution
- [x] Audit reference Kaggle notebook (`balraj98/deepglobe-land-cover-classification-deeplabv3`) and document outdated APIs & methodological bugs
- [x] Propose class-mapping options between 7 DeepGlobe classes and 5 synopsis classes

## Phase 2 — Experimental Design ✅
- [x] Finalize Option B taxonomy (`0–5` valid classes, `unknown=255` ignore index, dual 6-class & 5-class reporting) in [research/class_taxonomy.md](research/class_taxonomy.md)
- [x] Define leakage-free `70/15/15` (`562/120/121`) tile-level stratified split & `512×512` stride-484 grid tiling
- [x] Define preprocessing, Albumentations 2.x augmentations, and 30-dim Traditional ML feature pipeline
- [x] Select model portfolio across Traditional ML (RF, XGBoost, SVM), CNNs (FCN, U-Net, DeepLabV3+), and Transformers (SegFormer, Swin-UPerNet)
- [x] Define loss function (`0.5 * WeightedCE + 0.5 * MultiClassDice`), AMP, LR schedule, and 9 evaluation metrics + compute stats
- [x] Design Kaggle checkpointing, resume strategy, and experiment registry in [research/experimental_design.md](research/experimental_design.md)
- [x] Update [.gitignore](.gitignore), [README.md](README.md), and create [research/experiment_log.md](research/experiment_log.md)

## Phase 3 — Dataset Pipeline ✅
- [x] Create `requirements.txt` and `configs/base.yaml`
- [x] Implement `src/utils/reproducibility.py` (seed management, Kaggle/Colab/Local path resolver)
- [x] Implement `src/data/taxonomy.py` (RGB <-> canonical ID conversion, palette validation, train-only class weight computation)
- [x] Implement `src/data/splits.py` (stratified tile-level 70/15/15 splitter + manifest I/O)
- [x] Implement `src/data/tiling.py` (deterministic 5×5 `512×512` stride-484 tiler & manifest generator)
- [x] Implement `src/data/transforms.py` and `src/data/dataset.py` (Albumentations 2.x + PyTorch `Dataset` + DataLoader factory)
- [x] Implement `src/data/validation.py` (leakage assertions, shape/dtype/label domain checks)
- [x] Implement `src/visualization/eda.py` (class distribution, split balance, sample & augmented patch overlays)
- [x] Create `notebooks/01_dataset_exploration_and_prep.ipynb` for Kaggle execution
- [x] **User Action:** Run `01_dataset_exploration_and_prep.ipynb` on Kaggle and verify outputs (`562/120/121` split, max drift `1.33%`, `class_weights.json`)

## Phase 4 — Traditional ML Experiments (Group A) ✅
- [x] Implement `src/data/features.py` (30-dim spectral, index, spatial context, and Gabor/local texture feature extractor)
- [x] Implement stratified training pixel sampler strictly from the `562` train tiles (`300k` balanced pixels + `60k` SVM subset)
- [x] Implement `src/models/traditional_ml.py` (Random Forest, XGBoost GPU `hist`, RBF-SVM + Nyström-SVM)
- [x] Implement dense tiled pixel-wise test inference on all `121` full `2448×2448` test tiles (`724,914,495` valid test pixels)
- [x] Implement shared `src/evaluation/metrics.py` & `src/evaluation/registry.py`
- [x] Create `notebooks/02_traditional_ml.ipynb`
- [x] **User Action:** Run `02_traditional_ml.ipynb` on Kaggle and verify ML-01..ML-03 test metrics (`XGBoost` best at `0.3566` 6-cls mIoU / `0.4007` 5-cls mIoU)

## Phase 5 — Deep Learning Experiments (Group B) ✅
- [x] Implement `src/training/losses.py` (Weighted Cross-Entropy + Multi-Class Dice Loss with `ignore_index=255`)
- [x] Implement `src/training/engine.py` (AMP training loop, cosine warmup scheduler, early stopping, `last_checkpoint.pth` resume, `best_model.pth` saving, 2×GPU `DataParallel` support)
- [x] Implement sliding-window full-tile (`2448×2448`) validation & test evaluator with probability overlap averaging
- [x] Implement `src/models/cnn_models.py` (`DeepLabV3+`, `U-Net`, `FCN-ResNet50`)
- [x] Create `configs/deep_learning.yaml`
- [x] Create `notebooks/03_deeplabv3plus.ipynb` (mandatory model first, upgraded from `balraj98`)
- [x] Create `notebooks/04_unet_fcn.ipynb` (`U-Net` + `FCN-ResNet50`)
- [x] **User Action:** Run `03_deeplabv3plus.ipynb` on Kaggle GPU (`Test OA=88.37%`, `mIoU 6-cls=0.7396`, `mIoU 5-cls=0.7965`, `Macro F1=0.8425`)
- [x] **User Action:** Complete `U-Net (ResNet50)` in `04_unet_fcn.ipynb` (`Test OA=87.63%`, `mIoU 6-cls=0.7201`, `mIoU 5-cls=0.7828`, `Macro F1=0.8271`)
- [x] **User Action:** Complete `FCN-ResNet50` via 2-GPU DDP resume (`Test OA=87.45%`, `mIoU 6-cls=0.7195`, `mIoU 5-cls=0.7779`, `Macro F1=0.8280`)

## Phase 6 — Transformer Experiments (Group C) 🔄 (In Progress)
- [x] Upgrade `src/training/engine.py` and `src/data/dataset.py` for Kaggle `2× T4` multi-GPU `DataParallel` + `persistent_workers`
- [x] Implement `src/models/transformer_models.py` (`SegFormer nvidia/mit-b2` & `Swin-UPerNet openmmlab/upernet-swin-tiny`)
- [x] Create `configs/transformers.yaml`
- [x] Create `notebooks/05_segformer.ipynb` (Priority 1 Transformer, `2× T4`)
- [x] Create `notebooks/06_swin_upernet.ipynb` (Priority 2 Transformer, `2× T4`)
- [ ] **User Action:** Run `05_segformer.ipynb` on Kaggle `GPU T4 x2` and upload `phase6_tr01_segformer_results.zip`
- [ ] **User Action:** Run `06_swin_upernet.ipynb` on Kaggle `GPU T4 x2` and upload `phase6_tr02_swin_results.zip`
- [ ] Implement `src/models/transformer_models.py` (`SegFormer mit-b2`, `Swin-UPerNet swin-tiny` with logit upsampling & ImageNet-1k encoder init)
- [ ] Create `notebooks/05_segformer.ipynb` (Priority 1 Transformer)
- [ ] **User Action:** Run `05_segformer.ipynb` on Kaggle GPU and log results
- [ ] Create `notebooks/06_swin_upernet.ipynb` (Priority 2 Transformer)
- [ ] **User Action:** Run `06_swin_upernet.ipynb` on Kaggle GPU and log results

## Phase 7 — Model Comparison & Best Model Selection 🔄 (Visual Report Ready)
- [x] Consolidate `experiment_registry.csv` across completed experiments (`rebuild_registry` in `src/evaluation/registry.py`)
- [x] Implement `src/visualization/comparison.py` (overall & per-class IoU bars, Precision/Recall/F1 heatmaps, loss/mIoU curves, confusion matrix grid, efficiency vs. mIoU, multi-model classified map strips)
- [x] Create `notebooks/07_model_comparison.ipynb` (CPU-only, auto-merges Kaggle inputs & generates `mentor_visual_report.zip`)
- [ ] **User Action:** Run `07_model_comparison.ipynb` on Kaggle CPU (with `outputs_bundle.zip` attached) for immediate mentor figures, then re-run once Group C finishes to select the final best model

## Phase 8 — Research Paper Preparation ⏳
- [ ] Generate publication-quality tables (Markdown & LaTeX) and 300-DPI figures from actual experimental logs
- [ ] Prepare paper sections in `research/paper_draft.md` (Abstract through Conclusion, grounded strictly in verified metrics)
- [ ] Verify genuine academic citations (DOIs, authors, venues) for DeepGlobe, DeepLabV3+, U-Net, FCN, SegFormer, Swin, and remote sensing literature
- [ ] Document error analysis, class imbalance effects, and limitations

## Phase 9 — Multi-Temporal Urbanization, LST, ESV & GIS Study ⏳
- [ ] Select geographical study area (e.g., Dehradun / target Indian urban corridor) and historical vs. recent time periods
- [ ] Acquire cloud-free multi-temporal imagery via Google Earth Engine & `geemap` (Landsat / Sentinel-2)
- [ ] Address sensor/spatial domain adaptation between DeepGlobe (50 cm RGB) and multispectral GEE imagery
- [ ] Generate multi-temporal LULC maps and compute transition matrices (urban expansion vs. forest/agriculture/water/barren conversion)
- [ ] Compute Land Surface Temperature (LST) and Ecosystem Service Value (ESV) changes across periods
- [ ] Analyze human & environmental drivers and produce final GIS maps
