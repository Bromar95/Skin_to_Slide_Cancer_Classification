# 🔬 Skin to Slide: Cancer Classification at Two Scales

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://skin-to-slide-cancer.streamlit.app/)

**Live demo:** [https://skin-to-slide-cancer.streamlit.app/](https://skin-to-slide-cancer.streamlit.app/)

## 📌 Project Overview

This project applies one deep learning recipe to cancer images at two very different scales, then tests how far each result can be trusted:

1. **Skin surface (HAM10000):** 10,015 dermoscopy photos of pigmented skin lesions across 7 diagnoses, including melanoma.
2. **Tissue (PatchCamelyon, PCam):** 327,680 microscope patches of lymph node tissue, labeled metastatic cancer or no cancer.

Both use an EfficientNet-B0 pretrained on ImageNet, fine-tuned in PyTorch, explained with Grad-CAM and served in a [live Streamlit app](https://skin-to-slide-cancer.streamlit.app/). The focus is on what a headline score hides: photos of the same lesion leaking across splits, exact duplicate patches, a labeling rule the model ignores, and where the model actually looks.

> For learning and research only. Not a diagnostic tool.

---

## 📂 Repository Files

| File / Folder | Description |
|---|---|
| `skin_to_slide.ipynb` | The full project in 12 sections: exploration, splits, training, evaluation and Grad-CAM for both datasets, a two-scale comparison, the demo and the conclusion |
| `figures/` | All 12 figures produced by the notebook |
| `output/` | Test results, leakage and duplicate checks, Grad-CAM measurements, PCam test predictions and the two-scale comparison |
| `output/models/` | Trained weights for all 4 models and their training history |
| `output/splits/` | The lesion-level split used for HAM10000, and the leaky image-level split used for comparison |
| `app.py` | Streamlit app: upload a dermoscopy photo or tissue patch and get probabilities with a Grad-CAM overlay |
| `requirements.txt` | Packages for the Streamlit app (CPU PyTorch) |
| `demo_examples/` | Two dermoscopy photos and two tissue patches for the demo, each labeled with its true diagnosis in the app |
| `LICENSE` | MIT (code only; see **Data and License** for the datasets) |

---

## 🗂️ Datasets

| Dataset | Images | Labels | Unit of independence |
|---|---|---|---|
| [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) | 10,015 dermoscopy photos (600 x 450) | 7 diagnoses | 7,470 lesions |
| [PatchCamelyon](https://github.com/basveeling/pcam) | 327,680 H&E patches (96 x 96) | Cancer if the center 32 x 32 pixels contain tumor | 399 whole-slide images |

---

## 🧹 Data Preparation

- **HAM10000 split by lesion:** 70/15/15, stratified by diagnosis, so every photo of a lesion stays in one split (6,981 / 1,532 / 1,502 photos, 0 shared lesions). Images were resized once to 256 x 256 and cropped to 224 x 224, with flips, 90-degree rotations and small brightness and contrast changes for training.
- **PCam official split:** 262,144 / 32,768 / 32,768 patches, 50% cancer in every split, 0 shared slides. Patches were used at their original 96 x 96 size with flips, rotations and small brightness and contrast changes.
- **Training:** AdamW, learning rate 3e-4 with cosine decay. HAM10000 ran 12 epochs (best validation balanced accuracy kept). PCam ran 3 epochs (best validation AUROC kept).
- **Confidence intervals** resample lesions (HAM10000) or slides (PCam), 1,000 times, because photos of one lesion and patches of one slide are not independent.

---

## 🛠️ Skills and Tools

- **Deep learning:** PyTorch 2 (Apple Silicon GPU), timm, transfer learning, class-weighted loss
- **Explainable AI:** Grad-CAM (pytorch-grad-cam), quantitative map scoring, model randomization sanity check
- **Medical imaging:** dermoscopy, H&E histopathology patches, HDF5 data streaming with h5py
- **Study design:** lesion-level splits, leakage simulation, duplicate detection, slide- and lesion-level bootstrap
- **Deployment:** Streamlit Community Cloud app, plus a Gradio demo inside the notebook
- **Analysis:** pandas, NumPy, SciPy, scikit-learn, Matplotlib

---

## 📈 Questions Answered

1. How much would a random image split inflate the skin cancer score?
2. What does class weighting actually change for melanoma?
3. Does the PCam benchmark contain duplicates, and do they matter?
4. Does the tissue model follow the rule that defines its labels?
5. Where do the two models look, and do the maps pass a sanity check?
6. How do the two scales compare at the same operating point?

---

## 💡 Key Insights

### 1. Nearly half the skin photos share a lesion with another photo

1,956 of the 7,470 lesions have 2 to 6 photos, covering 4,501 photos (45%). Melanoma is affected most: 79.3% of melanoma photos belong to a lesion with more than one photo. Every cancer diagnosis was confirmed by biopsy, while 3,704 of the 6,705 moles were labeled by follow-up and 503 by expert consensus.

<img src="figures/01_ham_examples.png" width="650">

<img src="figures/02_ham_class_balance.png" width="750">

Across 1,000 random image-level splits, **35.1%** of test photos (range 31.1% to 38.6%) had a photo of the same lesion in training. The lesion-level split has 0%.

<img src="figures/03_ham_split_leakage.png" width="600">

### 2. Leakage, measured: a random split would overstate melanoma recall by 15 points

A model trained and tested on a random image-level split, for comparison only:

| HAM10000 test photos | Balanced accuracy | Melanoma recall |
|---|---|---|
| Leaky split, all test photos | 0.810 | 0.772 |
| Leaky split, lesion **seen** in training | **0.857** | **0.840** |
| Leaky split, lesion **not seen** in training | 0.761 | 0.656 |
| Lesion-level split (reported) | 0.733 | 0.623 |

<img src="figures/06_ham_leakage_measured.png" width="600">

### 3. Class weighting raised melanoma recall from 52.7% to 62.3% by moving the decision point

| HAM10000 test (95% CI) | Unweighted | Class-weighted |
|---|---|---|
| Balanced accuracy | 0.668 (0.606 to 0.734) | **0.733 (0.681 to 0.789)** |
| Melanoma recall | 0.527 (0.433 to 0.620) | **0.623 (0.532 to 0.709)** |
| Melanoma precision | 0.591 (0.483 to 0.689) | 0.448 (0.362 to 0.537) |
| Melanoma AUROC | 0.906 (0.877 to 0.933) | 0.891 (0.861 to 0.921) |
| Malignant sensitivity | 0.669 (0.601 to 0.736) | **0.800 (0.747 to 0.853)** |
| Malignant specificity | 0.928 (0.907 to 0.946) | 0.851 (0.827 to 0.874) |

Melanoma AUROC did not improve, so weighting did not make the model better at ranking melanoma. It traded false alarms for fewer missed cancers: the weighted model calls 99 of 1,004 moles melanoma (36 before), and misses 26 of 167 melanomas (60 before). Every rare class gained recall.

<img src="figures/04_ham_learning_curves.png" width="750">

<img src="figures/05_ham_confusion_matrices.png" width="800">

### 4. PCam has exact duplicate patches, but they barely move the score

No slide is shared between splits, but many patches appear more than once with identical pixels and identical labels (some over 12 times):

| PCam split | Extra copies | Share of split |
|---|---|---|
| Train | 42,117 | 16.1% |
| Validation | 4,660 | 14.2% |
| Test | 3,385 | 10.3% |

| PCam test (95% CI, by slide) | Official (32,768) | Deduplicated (29,383) |
|---|---|---|
| AUROC | 0.945 (0.928 to 0.961) | 0.947 (0.929 to 0.964) |
| Sensitivity at 0.5 | 0.684 (0.603 to 0.768) | 0.700 (0.617 to 0.782) |
| Specificity at 0.5 | 0.980 (0.975 to 0.984) | 0.980 (0.975 to 0.984) |

Test AUROC (0.945) fell below validation AUROC (0.966), and at the default 0.5 cutoff the model missed about 1 in 3 cancer patches.

<img src="figures/07_pcam_examples.png" width="700">

### 5. The tissue model ignores the rule that defines its labels

A PCam patch is labeled cancer only if tumor sits in its center 32 x 32 pixels. Of the 97 test patches with tumor **only in the border** (labeled "no cancer"), the model called **47.4%** cancer, against **1.7%** of patches with no tumor at all.

<img src="figures/08_pcam_test_roc_and_border.png" width="750">

### 6. Grad-CAM: the skin model looks at the lesion, the tissue model looks at the whole patch

**Tissue:** the median share of the Grad-CAM map inside the 32 x 32 label region stayed below an even spread (0.111) in every group, even for correct cancer calls (0.084 at the last layer, 0.105 at an earlier layer). For border-only patches called cancer, the maps point to the border tumor.

<img src="figures/09_pcam_gradcam.png" width="750">

**Skin:** for correct melanoma calls, only 28% of the map fell in the outer ring of the image (75% of its area), and no photo had most of its map there, so no ruler or corner shortcut was seen at this resolution.

<img src="figures/10_ham_gradcam.png" width="750">

**Sanity check passed:** maps from untrained networks with random weights barely matched the trained maps (median rank correlation -0.07 and 0.03 for PCam, -0.27 for HAM10000), so the maps reflect what the models learned.

### 7. Two scales, one question

With each model's threshold set on its own validation set for 90% specificity:

| Cancer vs not (95% CI) | AUROC | Sensitivity | Specificity |
|---|---|---|---|
| Skin: malignant vs benign | 0.911 (0.891 to 0.931) | 0.738 (0.678 to 0.797) | 0.892 (0.871 to 0.913) |
| Tissue: cancer vs no cancer | 0.947 (0.929 to 0.964) | 0.848 (0.794 to 0.900) | 0.910 (0.900 to 0.920) |

For PCam, moving the threshold from 0.5 to the validation-chosen 0.094 raised sensitivity from 0.700 to 0.848.

<img src="figures/11_scale_comparison_roc.png" width="500">

### 8. Live demo

**[https://skin-to-slide-cancer.streamlit.app/](https://skin-to-slide-cancer.streamlit.app/)**

Upload a dermoscopy photo or a tissue patch, or pick one of four examples, to see the model's probabilities, whether the result is above the 90%-specificity screening threshold, and a Grad-CAM overlay. Two examples are deliberate mistakes: a mole the model calls melanoma at 97.6%, and a border-only tissue patch it calls cancer at 91.7% while the map points outside the label region. The app may take about a minute to wake up if nobody has used it recently.

<img src="figures/12_demo.png" width="750">

---

## ⚠️ Limitations

- **No external test set.** Both models were tested only on held-out data from their own dataset.
- **HAM10000:** dermoscopy only, with lesions centered in the frame. Skin tone is not recorded in the metadata, so performance across skin tones cannot be checked. Many mole labels come from follow-up, not biopsy.
- **PCam:** patch-level labels only, while pathologists diagnose whole slides. The test set has only 97 border-only patches.
- **Grad-CAM is coarse** (7 x 7 for skin, 3 x 3 and 6 x 6 for tissue). It shows where a model looks, not why, and centered lesions make "looks at the lesion" partly a matter of framing.
- **Thresholds matter.** PCam results differ a lot between 0.5 and a validation-chosen threshold; a new setting would need its own.
- **One split and one training run per model.**

---

## 🔁 How to Reproduce

**1. Download the data** into `data/`:
- [HAM10000 on Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000): put `HAM10000_images_part_1/`, `HAM10000_images_part_2/` and `HAM10000_metadata.csv` in `data/ham10000/`
- [PatchCamelyon](https://github.com/basveeling/pcam): put the 6 `.h5` files and 3 `_meta.csv` files in `data/pcam/` (unzip the `.h5.gz` files)

**2. Create the environment:**
```bash
conda create -n skin python=3.11 -y
conda activate skin
pip install torch torchvision timm h5py grad-cam gradio pandas numpy scikit-learn matplotlib pillow tqdm ipykernel ipywidgets
python -m ipykernel install --user --name skin --display-name "Python (skin)"
```

**3. Run the app locally (optional):** `pip install streamlit`, then `streamlit run app.py`.

**4. Run the notebook** with the `Python (skin)` kernel. The trained weights in `output/models/` load automatically, so a full run takes about 10 to 15 minutes on an Apple Silicon Mac. To retrain, set `RETRAIN = True` (about 52 minutes for the three HAM10000 models and 47 minutes for PCam).

---

## 📚 References

- Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*. 2018;5:180161.
- Veeling BS, Linmans J, Winkens J, Cohen T, Welling M. Rotation equivariant CNNs for digital pathology. *MICCAI*. 2018.
- Bejnordi BE, Veta M, van Diest PJ, et al. Diagnostic assessment of deep learning algorithms for detection of lymph node metastases in women with breast cancer. *JAMA*. 2017;318(22):2199-2210.
- Tan M, Le QV. EfficientNet: rethinking model scaling for convolutional neural networks. *ICML*. 2019.
- Selvaraju RR, Cogswell M, Das A, et al. Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV*. 2017.
- Adebayo J, Gilmer J, Muelly M, et al. Sanity checks for saliency maps. *NeurIPS*. 2018.

---

## 📄 Data and License

The code is released under the [MIT License](LICENSE). The datasets keep their own licenses: HAM10000 is CC BY-NC 4.0 (non-commercial use, with attribution to Tschandl et al. 2018), which covers the two dermoscopy photos in `demo_examples/`. PatchCamelyon is CC0. The raw datasets are not included in this repository.
