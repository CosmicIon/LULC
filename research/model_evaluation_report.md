# Detailed Model Evaluation Report (Phases 1–5 Complete)

**Project:** Impact of Urbanization on Land Use Land Cover Change Using Machine Learning, Remote Sensing and GIS Techniques  
**Team ID:** `MP2026CSE70` (Aryan, Harsh Nivedan, Harshit Suyal)  
**Supervisor:** Dr. Hemant Singh Pokhariya  
**Benchmark Dataset:** DeepGlobe Land Cover Classification (`803` labeled `2448×2448` tiles split `70/15/15` into `562` train / `120` val / `121` test)  
**Test Evaluation Scope:** **100% full-resolution evaluation across all `121` held-out test tiles = `724,914,495` valid pixels** (`202,689` `Unknown` pixels excluded via `ignore_index=255`).

---

## 1. Ground-Truth Test Set Class Distribution (`121` Tiles)

| Class ID | Class Name | Synopsis Target? | Valid Test Pixels | Test Pixel Share (%) |
| :---: | :--- | :---: | ---: | ---: |
| `0` | **Urban** | Yes | 87,967,048 | 12.13% |
| `1` | **Agriculture** | Yes | 414,104,692 | 57.12% |
| `2` | **Rangeland** | Auxiliary (6th class) | 60,169,592 | 8.30% |
| `3` | **Forest** | Yes | 78,682,906 | 10.85% |
| `4` | **Water** | Yes | 24,485,866 | 3.38% |
| `5` | **Barren Land** | Yes | 59,504,391 | 8.21% |
| **Total** | **6 Valid Classes** | — | **724,914,495** | **100.00%** |

---

## 2. Evaluation Metric Definitions & Calculation Formulas

All metrics are computed from a single **global `6×6` confusion matrix** $C$ accumulated over all `724,914,495` valid test pixels (preventing empty-class distortion from per-image averaging). For each class $c \in \{0,\dots,5\}$:
$$\mathrm{TP}_c = C_{c,c}, \qquad \mathrm{FP}_c = \sum_{i \neq c} C_{i,c}, \qquad \mathrm{FN}_c = \sum_{j \neq c} C_{c,j}$$

1. **Overall Accuracy (OA):**
   $$\mathrm{OA} = \frac{\sum_{c=0}^{5} \mathrm{TP}_c}{\sum_{i=0}^{5}\sum_{j=0}^{5} C_{i,j}}$$
2. **Per-Class Precision:**
   $$\mathrm{Precision}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c}$$
3. **Per-Class Recall:**
   $$\mathrm{Recall}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}$$
4. **Per-Class F1-Score & Dice Coefficient** *(identical for mutually exclusive multi-class argmax predictions)*:
   $$\mathrm{F1}_c = \mathrm{Dice}_c = \frac{2\,\mathrm{TP}_c}{2\,\mathrm{TP}_c + \mathrm{FP}_c + \mathrm{FN}_c}$$
5. **Per-Class Intersection over Union (IoU / Jaccard):**
   $$\mathrm{IoU}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c + \mathrm{FN}_c}$$
6. **Macro Averages (6-Class DeepGlobe Benchmark vs. 5-Class Synopsis Subset):**
   * **6-Class Macro Metric** = unweighted mean across all 6 classes (`0, 1, 2, 3, 4, 5`).
   * **5-Class Synopsis Macro Metric** = unweighted mean across the 5 synopsis classes `{0: Urban, 1: Agriculture, 3: Forest, 4: Water, 5: Barren Land}`.

---

## 3. Master Summary Table (All 6 Completed Models)

| Model (`exp_id`) | Group | Overall Acc. | Precision (6-cls) | Recall (6-cls) | Macro F1 / Dice (6-cls) | **mIoU (6-cls)** | Macro F1 (5-cls) | **mIoU (5-cls)** | Params | Model Size | Train Time | Infer / Tile | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **SVM-RBF-Nyström** (`ml_03`) | A (ML) | 0.5003 | 0.4300 | 0.5648 | 0.4554 | **0.3047** | 0.5055 | **0.3428** | 9,222 | 0.28 MB | 116.5s | 13.46s | CPU |
| **Random Forest** (`ml_01`) | A (ML) | 0.5154 | 0.4682 | 0.5866 | 0.4904 | **0.3369** | 0.5436 | **0.3790** | 792,378 | 29.92 MB | 67.5s | 27.21s | CPU |
| **XGBoost-Hist** (`ml_02`) | A (ML) | 0.5403 | 0.4850 | 0.6023 | 0.5118 | **0.3566** | 0.5660 | **0.4007** | 660,798 | 9.40 MB | 14.5s | 12.91s | CPU/GPU |
| **FCN-ResNet50** (`dl_01`) | B (CNN) | 0.8745 | 0.8143 | 0.8435 | 0.8280 | **0.7195** | 0.8739 | **0.7779** | 32.95M | 126.01 MB | 317.9m | 0.89s | 5,653.6 MB |
| **U-Net (ResNet50)** (`dl_02`) | B (CNN) | 0.8763 | 0.8234 | 0.8315 | 0.8271 | **0.7201** | 0.8768 | **0.7828** | 32.52M | 124.40 MB | 317.7m | 0.69s | 4,142.8 MB |
| **DeepLabV3+ (ResNet50)** (`dl_03`) | B (CNN) | **0.8837** | **0.8336** | **0.8518** | **0.8425** | **0.7396** | **0.8858** | **0.7965** | **26.68M** | **102.12 MB** | 291.8m | **0.67s** | **3,412.5 MB** |

*(Note: Group C Transformer models — SegFormer `nvidia/mit-b2` and Swin-UPerNet `swin-tiny` — are pending full training completion on Kaggle.)*

---

## 4. Detailed Per-Model & Per-Class Breakdown

### 4.1 ML-03: SVM-RBF-Nyström (`ml_03_svm_nystrom_30feat_seed42`)
* **Val Probe mIoU (6-cls / 5-cls):** `0.3837` / `0.4129` | **Test OA:** `0.5003` | **Test mIoU (6-cls / 5-cls):** `0.3047` / `0.3428`

| Class | Precision | Recall | F1-Score | Dice | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban** | 0.4819 | 0.6904 | 0.5676 | 0.5676 | 0.3962 |
| **Agriculture** | 0.8601 | 0.4303 | 0.5736 | 0.5736 | 0.4022 |
| **Rangeland** | 0.1840 | 0.2318 | 0.2051 | 0.2051 | 0.1143 |
| **Forest** | 0.4410 | 0.7605 | 0.5582 | 0.5582 | 0.3872 |
| **Water** | 0.3710 | 0.7423 | 0.4947 | 0.4947 | 0.3287 |
| **Barren Land** | 0.2421 | 0.5338 | 0.3331 | 0.3331 | 0.1998 |

**Row-Normalized Test Confusion Matrix (%):**
| True \ Pred | Urban | Agriculture | Rangeland | Forest | Water | Barren Land |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Urban** | **69.0%** | 4.5% | 6.5% | 5.8% | 4.2% | 10.0% |
| **Agriculture** | 11.0% | **43.0%** | 10.3% | 12.4% | 5.5% | 17.8% |
| **Rangeland** | 12.6% | 14.1% | **23.2%** | 24.8% | 3.5% | 21.9% |
| **Forest** | 4.1% | 7.8% | 7.7% | **76.0%** | 1.3% | 3.1% |
| **Water** | 6.9% | 4.2% | 5.3% | 4.2% | **74.2%** | 5.2% |
| **Barren Land** | 12.2% | 15.7% | 10.2% | 6.1% | 2.4% | **53.4%** |

---

### 4.2 ML-01: Random Forest (`ml_01_rf_30feat_seed42`)
* **Val Probe mIoU (6-cls / 5-cls):** `0.4051` / `0.4337` | **Test OA:** `0.5154` | **Test mIoU (6-cls / 5-cls):** `0.3369` / `0.3790`

| Class | Precision | Recall | F1-Score | Dice | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban** | 0.4788 | 0.7045 | 0.5701 | 0.5701 | 0.3987 |
| **Agriculture** | 0.8721 | 0.4366 | 0.5819 | 0.5819 | 0.4103 |
| **Rangeland** | 0.1941 | 0.2667 | 0.2247 | 0.2247 | 0.1266 |
| **Forest** | 0.4422 | 0.7924 | 0.5676 | 0.5676 | 0.3962 |
| **Water** | 0.5633 | 0.7454 | 0.6416 | 0.6416 | 0.4724 |
| **Barren Land** | 0.2587 | 0.5743 | 0.3568 | 0.3568 | 0.2171 |

**Row-Normalized Test Confusion Matrix (%):**
| True \ Pred | Urban | Agriculture | Rangeland | Forest | Water | Barren Land |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Urban** | **70.5%** | 4.9% | 6.9% | 6.2% | 2.0% | 9.5% |
| **Agriculture** | 11.7% | **43.7%** | 11.8% | 12.7% | 2.5% | 17.6% |
| **Rangeland** | 12.3% | 12.5% | **26.7%** | 25.1% | 2.0% | 21.5% |
| **Forest** | 3.5% | 7.0% | 6.2% | **79.2%** | 0.5% | 3.5% |
| **Water** | 7.6% | 4.8% | 5.0% | 4.4% | **74.5%** | 3.6% |
| **Barren Land** | 11.9% | 13.4% | 9.1% | 7.2% | 0.9% | **57.4%** |

---

### 4.3 ML-02: XGBoost-Hist (`ml_02_xgb_30feat_seed42`) — *Best Group A Model*
* **Val Probe mIoU (6-cls / 5-cls):** `0.4236` / `0.4535` | **Test OA:** `0.5403` | **Test mIoU (6-cls / 5-cls):** `0.3566` / `0.4007`

| Class | Precision | Recall | F1-Score | Dice | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban** | 0.4896 | 0.7257 | 0.5847 | 0.5847 | 0.4132 |
| **Agriculture** | 0.8768 | 0.4714 | 0.6132 | 0.6132 | 0.4421 |
| **Rangeland** | 0.1989 | 0.3037 | 0.2404 | 0.2404 | 0.1366 |
| **Forest** | 0.4828 | 0.7875 | 0.5986 | 0.5986 | 0.4272 |
| **Water** | 0.5788 | 0.7563 | 0.6557 | 0.6557 | 0.4878 |
| **Barren Land** | 0.2829 | 0.5690 | 0.3779 | 0.3779 | 0.2330 |

**Row-Normalized Test Confusion Matrix (%):**
| True \ Pred | Urban | Agriculture | Rangeland | Forest | Water | Barren Land |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Urban** | **72.6%** | 5.1% | 7.5% | 4.7% | 1.8% | 8.3% |
| **Agriculture** | 11.7% | **47.1%** | 12.9% | 10.8% | 2.3% | 15.2% |
| **Rangeland** | 11.8% | 13.7% | **30.4%** | 22.0% | 2.2% | 19.9% |
| **Forest** | 3.1% | 6.7% | 7.5% | **78.8%** | 0.5% | 3.4% |
| **Water** | 7.0% | 5.1% | 5.8% | 3.4% | **75.6%** | 3.1% |
| **Barren Land** | 11.7% | 13.7% | 10.6% | 6.0% | 1.2% | **56.9%** |

---

### 4.4 DL-01: FCN-ResNet50 (`dl_01_fcn_resnet50_seed42`)
* **Full-Tile Val mIoU (6-cls / 5-cls):** `0.7263` / `0.7800` (Best Epoch `25/33`) | **Test OA:** `0.8745` | **Test mIoU (6-cls / 5-cls):** `0.7195` / `0.7779`

| Class | Precision | Recall | F1-Score | Dice | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban** | 0.8557 | 0.8932 | 0.8740 | 0.8740 | 0.7762 |
| **Agriculture** | 0.9454 | 0.9060 | 0.9253 | 0.9253 | 0.8609 |
| **Rangeland** | 0.6088 | 0.5887 | 0.5986 | 0.5986 | 0.4271 |
| **Forest** | 0.8230 | 0.9134 | 0.8659 | 0.8659 | 0.7634 |
| **Water** | 0.8781 | 0.9074 | 0.8925 | 0.8925 | 0.8059 |
| **Barren Land** | 0.7749 | 0.8524 | 0.8118 | 0.8118 | 0.6832 |

**Row-Normalized Test Confusion Matrix (%):**
| True \ Pred | Urban | Agriculture | Rangeland | Forest | Water | Barren Land |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Urban** | **89.3%** | 5.0% | 1.8% | 0.5% | 0.3% | 3.1% |
| **Agriculture** | 2.0% | **90.6%** | 3.5% | 1.7% | 0.3% | 1.9% |
| **Rangeland** | 4.1% | 17.5% | **58.9%** | 12.4% | 1.6% | 5.6% |
| **Forest** | 0.0% | 2.3% | 5.3% | **91.3%** | 0.1% | 0.9% |
| **Water** | 0.5% | 4.5% | 2.9% | 0.1% | **90.7%** | 1.2% |
| **Barren Land** | 3.9% | 6.4% | 2.8% | 1.1% | 0.6% | **85.2%** |

---

### 4.5 DL-02: U-Net (`dl_02_unet_resnet50_seed42`)
* **Full-Tile Val mIoU (6-cls / 5-cls):** `0.7270` / `0.7824` (Best Epoch `22/30`) | **Test OA:** `0.8763` | **Test mIoU (6-cls / 5-cls):** `0.7201` / `0.7828`

| Class | Precision | Recall | F1-Score | Dice | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban** | 0.8595 | 0.8849 | 0.8720 | 0.8720 | 0.7730 |
| **Agriculture** | 0.9327 | 0.9215 | 0.9270 | 0.9270 | 0.8640 |
| **Rangeland** | 0.6029 | 0.5558 | 0.5784 | 0.5784 | 0.4069 |
| **Forest** | 0.8485 | 0.9146 | 0.8803 | 0.8803 | 0.7862 |
| **Water** | 0.8944 | 0.8988 | 0.8966 | 0.8966 | 0.8125 |
| **Barren Land** | 0.8027 | 0.8137 | 0.8082 | 0.8082 | 0.6781 |

**Row-Normalized Test Confusion Matrix (%):**
| True \ Pred | Urban | Agriculture | Rangeland | Forest | Water | Barren Land |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Urban** | **88.5%** | 5.5% | 3.1% | 0.6% | 0.2% | 2.2% |
| **Agriculture** | 1.9% | **92.1%** | 3.3% | 0.9% | 0.2% | 1.5% |
| **Rangeland** | 3.0% | 22.7% | **55.6%** | 12.9% | 1.7% | 4.2% |
| **Forest** | 0.0% | 4.6% | 2.9% | **91.5%** | 0.1% | 0.9% |
| **Water** | 0.8% | 4.4% | 3.5% | 0.2% | **89.9%** | 1.3% |
| **Barren Land** | 4.8% | 7.4% | 4.5% | 1.3% | 0.6% | **81.4%** |

---

### 4.6 DL-03: DeepLabV3+ (`dl_03_deeplabv3plus_resnet50_seed42`) — *Overall Leader So Far*
* **Full-Tile Val mIoU (6-cls / 5-cls):** `0.7385` / `0.7907` (Best Epoch `26/34`) | **Test OA:** `0.8837` | **Test mIoU (6-cls / 5-cls):** `0.7396` / `0.7965`

| Class | Precision | Recall | F1-Score | Dice | IoU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Urban** | 0.8583 | **0.9080** | **0.8824** | **0.8824** | **0.7896** |
| **Agriculture** | 0.9402 | 0.9169 | **0.9284** | **0.9284** | **0.8664** |
| **Rangeland** | **0.6244** | **0.6268** | **0.6256** | **0.6256** | **0.4552** |
| **Forest** | **0.8690** | 0.9001 | **0.8843** | **0.8843** | **0.7926** |
| **Water** | 0.8857 | **0.9180** | **0.9016** | **0.9016** | **0.8208** |
| **Barren Land** | **0.8241** | 0.8409 | **0.8325** | **0.8325** | **0.7130** |

**Row-Normalized Test Confusion Matrix (%):**
| True \ Pred | Urban | Agriculture | Rangeland | Forest | Water | Barren Land |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Urban** | **90.8%** | 4.3% | 2.2% | 0.5% | 0.2% | 2.1% |
| **Agriculture** | 2.0% | **91.7%** | 3.5% | 1.1% | 0.3% | 1.4% |
| **Rangeland** | 3.6% | 20.7% | **62.7%** | 8.7% | 1.7% | 2.6% |
| **Forest** | 0.0% | 4.1% | 4.3% | **90.0%** | 0.1% | 1.4% |
| **Water** | 0.5% | 3.2% | 3.5% | 0.2% | **91.8%** | 0.9% |
| **Barren Land** | 4.4% | 6.5% | 3.6% | 0.9% | 0.5% | **84.1%** |

---

## 5. Cross-Model Analytical Observations for Mentor Review

1. **Class-Wise Performance Hierarchy (Best Model `DeepLabV3+`):**
   * **Easiest classes:** `Agriculture` (`0.8664` IoU / `0.9284` F1), `Water` (`0.8208` IoU / `0.9016` F1), `Forest` (`0.7926` IoU / `0.8843` F1), and `Urban` (`0.7896` IoU / `0.8824` F1) all achieve `0.88–0.93` F1-score.
   * **Hardest classes:** `Barren Land` (`0.7130` IoU / `0.8325` F1) and `Rangeland` (`0.4552` IoU / `0.6256` F1).
2. **Why `Rangeland` Is Consistently Hardest Across All 6 Models:**
   * Even in `DeepLabV3+`, `20.7%` of true `Rangeland` pixels are misclassified as `Agriculture` and `8.7%` as `Forest` (in `U-Net`: `22.7%` and `12.9%`), because natural grass/scrubland shares spectral and textural overlap with fallow croplands and sparse tree canopy.
   * This empirically validates our **Phase 2 Option B decision** to keep `Rangeland` separate from the 5 synopsis classes: reporting 5-class synopsis mIoU (`0.7965`) alongside 6-class benchmark mIoU (`0.7396`) avoids hiding or artificially inflating errors on the 5 synopsis categories.
3. **Why Traditional ML Struggled on `Agriculture` Recall (`43.0%–47.1%`):**
   * Because Group A trained on class-balanced pixel samples (`50,000` per class), the learned prior shifted away from `Agriculture`'s natural `57.9%` dominance — yielding high `Agriculture` precision (`86.0%–87.7%`) and strong `Water`/`Forest` recall (`74.2%–79.2%`), while misclassifying dry/fallow agricultural fields as `Barren Land` (`15.2%–17.8%`) and `Rangeland` (`10.3%–12.9%`).
4. **Why `DeepLabV3+` Led Group B (`+0.0195` mIoU Over `U-Net` & `+0.0201` Over `FCN`):**
   * With the exact same `ResNet50` ImageNet-1k encoder, `DeepLabV3+`'s **ASPP** multi-scale dilated pooling captures broader land-use context (`Rangeland` IoU `0.4552` vs. `0.4069` for U-Net; `Barren Land` IoU `0.7130` vs. `0.6781`) while requiring **18% fewer parameters** (`26.68M` vs. `32.52M`) and **lower VRAM** (`3,412.5 MB` vs. `4,142.8 MB` / `5,653.6 MB`).
