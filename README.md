# Impact of Urbanization on Land Use Land Cover (LULC) Change Using ML, Remote Sensing & GIS

**B.Tech Major Project (CSE — AI & ML) | Graphic Era Deemed to be University, Dehradun**  
**Project Team ID:** `MP2026CSE70` (Aryan, Harsh Nivedan, Harshit Suyal)  
**Supervisor:** Dr. Hemant Singh Pokhariya

---

## Project Overview

This repository implements a reproducible, research-grade Land Use / Land Cover (LULC) semantic segmentation benchmark and multi-temporal urbanization study in two distinct stages:

1. **Stage 1 (Model Development & Fair Comparison — Phases 1–8):**  
   Compare Traditional ML (**Random Forest, XGBoost, SVM**), CNN Semantic Segmentation (**FCN, U-Net, DeepLabV3+**), and Transformer Semantic Segmentation (**SegFormer, Swin-UPerNet**) on the **DeepGlobe Land Cover Classification Dataset** under a unified split, loss/weighting protocol, and full-image evaluation suite.
2. **Stage 2 (Multi-Temporal Urbanization, LST & ESV Analysis — Phase 9):**  
   Apply GIS, Google Earth Engine (`geemap`), and remote sensing change detection on a dedicated geographical study area across historical and recent periods, assessing urban expansion, Land Surface Temperature (LST), Ecosystem Service Value (ESV), and socio-environmental drivers.

> **Important Scientific Note:** Stage 1 (DeepGlobe 50 cm RGB benchmark) and Stage 2 (multi-temporal study-area analysis via GEE) are strictly separated to avoid domain-shift errors across sensors and spatial resolutions.

---

## Repository Structure

```text
LULC/
├── dataset/                    # Gitignored local copy of DeepGlobe archive
├── data/
│   ├── raw/                    # Optional symlink/reference (gitignored)
│   ├── processed/              # Cached 512x512 tiles on cloud runtime (gitignored)
│   └── splits/                 # Tracked deterministic train/val/test CSV manifests
├── configs/                    # YAML/JSON hyperparameter & experiment configs
├── notebooks/                  # Kaggle-first (Colab-compatible) runnable notebooks
├── src/
│   ├── data/                   # Dataset loaders, class mapping, tiling, augmentations
│   ├── models/                 # Model builders (ML wrappers, CNNs, Transformers)
│   ├── training/               # Training loop, AMP, losses, checkpointing & resume
│   ├── evaluation/             # Confusion matrix, mIoU, F1, Dice, timing, VRAM
│   └── visualization/          # Loss curves, comparison plots, segmentation overlays
├── outputs/                    # Gitignored checkpoints, metrics JSON/CSV, predictions
├── research/
│   ├── class_taxonomy.md       # Verified 7->6 class mapping & pixel statistics
│   ├── experimental_design.md  # Full Phase 2 protocol & architecture specs
│   └── experiment_log.md       # Cross-session experiment registry log
├── Major Project Synopsisfinal.pdf
├── requirements.txt            # (Added in Phase 3)
├── README.md
└── .gitignore
```

---

## Computing Environment (Kaggle-First, Colab-Compatible)

All model training and evaluation runs on **Kaggle Notebooks** (GPU T4/P100) with local machine reserved for code authoring, Git management, and result review.

* **Kaggle Dataset Input Path:** `/kaggle/input/deepglobe-land-cover-classification-dataset/`
* **Kaggle Persistent Output Path:** `/kaggle/working/outputs/`
* **Cross-Session Continuity:** Every experiment logs its config, epoch history, best validation checkpoint (`best_model.pth`), resume checkpoint (`last_checkpoint.pth`), and test metrics JSON/CSV using a unified experiment registry.

---

## Documentation Index

* [Class Taxonomy & Mapping Specification](research/class_taxonomy.md)
* [Experimental Design & Fair Comparison Protocol](research/experimental_design.md)
* [Experiment Log & Registry](research/experiment_log.md)

---

## Attribution & References

* **DeepGlobe 2018 Dataset:** I. Demir et al., *"DeepGlobe 2018: A Challenge to Parse the Earth through Satellite Images,"* CVPR Workshops, 2018.
* **Kaggle Dataset Mirror:** `balraj98/deepglobe-land-cover-classification-dataset` ([Kaggle](https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset)).
* **Reference DeepLabV3+ Notebook:** Balraj Ashwath, *"DeepGlobe Land Cover Classification [DeepLabV3+]"* ([Kaggle](https://www.kaggle.com/code/balraj98/deepglobe-land-cover-classification-deeplabv3)). Adapted and upgraded to resolve deprecated `smp.utils` APIs, multi-class `softmax`/logits formulation, deterministic leakage-free 3-way splitting, full-tile evaluation, and mixed-precision checkpointing.
