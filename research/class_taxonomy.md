# Class Taxonomy & Label Mapping Specification

## 1. Verified Original Dataset Audit (`dataset/archive/`)

Inspected across all **1,146** rows in `metadata.csv` and all **803** training masks (`2448 × 2448` RGB PNGs = **4,812,141,312** total pixels):

| Original Class (`class_dict.csv`) | RGB Triplet | Pixel Count | Pixel Share (%) | Tiles Present (of 803) |
| :--- | :---: | ---: | ---: | :---: |
| `agriculture_land` | `(255, 255, 0)` | 2,778,345,257 | 57.74% | 722 (89.9%) |
| `forest_land` | `(0, 255, 0)` | 537,127,505 | 11.16% | 194 (24.2%) |
| `urban_land` | `(0, 255, 255)` | 519,877,839 | 10.80% | 649 (80.8%) |
| `rangeland` | `(255, 0, 255)` | 408,259,879 | 8.48% | 522 (65.0%) |
| `barren_land` | `(255, 255, 255)` | 406,664,162 | 8.45% | 428 (53.3%) |
| `water` | `(0, 0, 255)` | 159,404,064 | 3.31% | 478 (59.5%) |
| `unknown` | `(0, 0, 0)` | 2,462,606 | 0.05% | 159 (19.8%) |

* **Integrity:** Zero off-palette RGB values exist in any of the 803 masks.
* **Official `valid` (171) & `test` (172) folders:** Contain satellite JPEGs only (`mask_path` is empty). All supervised training, validation, and testing must derive strictly from the **803** labeled `train/` tiles.

---

## 2. Approved Mapping Strategy: Option B (6 Valid Classes + `unknown` Ignored)

### Why Option B?
The project synopsis defines **5 primary LULC classes**: *Forest, Water, Urban, Agriculture, Barren Land*. However, DeepGlobe contains a sixth physical land-cover class, **`rangeland`** (8.48% of pixels, appearing in 522 of 803 tiles), representing non-forest, non-agricultural natural grass, scrubland, and pastures.

Merging `rangeland` into `Forest`, `Agriculture`, or `Barren Land` would introduce label noise and alter ecological definitions (e.g., inflating tree cover or mixing green scrub with bare soil). Conversely, silently discarding 8.48% of labeled pixels removes meaningful spatial context.

Therefore, under **Option B**:
1. **Original masks on disk are never modified.**
2. **All models predict 6 valid physical LULC classes (IDs `0–5`)**; `unknown` (`RGB(0, 0, 0)`, 0.05%) is mapped to **`ignore_index = 255`** and excluded from loss gradients and evaluation metrics (matching standard DeepGlobe 2018 protocol).
3. **Dual Evaluation Reporting:** Every model reports:
   * **6-Class DeepGlobe Benchmark Metrics** (mIoU, Macro F1, OA, Dice across IDs `0–5`) — directly comparable with DeepGlobe literature.
   * **5-Class Synopsis Subset Metrics** (Macro IoU, Macro F1, per-class IoU/F1 across the 5 synopsis classes `{Urban, Agriculture, Forest, Water, Barren Land}`) — directly answering the synopsis objective without corrupting class semantics. *(Note: Full 6-class confusion matrix is still preserved so misclassifications into/from `Rangeland` remain completely transparent.)*

---

## 3. Canonical Class ID & Color Encoding Table

| Canonical ID | Class Name | Original DeepGlobe Name | Synopsis Target? | RGB Color |
| :---: | :--- | :--- | :---: | :---: |
| `0` | **Urban** | `urban_land` | Yes | `(0, 255, 255)` |
| `1` | **Agriculture** | `agriculture_land` | Yes | `(255, 255, 0)` |
| `2` | **Rangeland** | `rangeland` | Auxiliary (6th class) | `(255, 0, 255)` |
| `3` | **Forest** | `forest_land` | Yes | `(0, 255, 0)` |
| `4` | **Water** | `water` | Yes | `(0, 0, 255)` |
| `5` | **Barren Land** | `barren_land` | Yes | `(255, 255, 255)` |
| `255` | **Unknown (Ignore)** | `unknown` | Excluded (`ignore_index`) | `(0, 0, 0)` |

---

## 4. Class Imbalance Profile (Valid 6-Class Pixels)

Excluding `unknown` (`0.05%`), relative proportions among valid pixels (`4,809,678,706` pixels) are:

* `Agriculture` (`1`): **57.77%** (majority class — ~17.4× `Water`)
* `Forest` (`3`): **11.17%**
* `Urban` (`0`): **10.81%**
* `Rangeland` (`2`): **8.49%**
* `Barren Land` (`5`): **8.46%**
* `Water` (`4`): **3.31%** (minority class)

### Imbalance Mitigation Plan
* **Traditional ML (Group A):** Train on **class-balanced / inverse-frequency weighted** stratified pixel samples from the training split; evaluate on **unweighted, full test tiles** (true natural distribution).
* **Deep Learning & Transformers (Groups B & C):** Use a composite **`0.5 * WeightedCrossEntropyLoss + 0.5 * MultiClassDiceLoss`** (ignoring index `255`), where Cross-Entropy weights use smoothed inverse frequency $w_c \propto 1 / \sqrt{p_c}$ (normalized to mean 1.0) so rare classes (`Water`, `Barren Land`) receive stronger gradients without destabilizing optimization.
