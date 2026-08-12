# Global Landslide Inventory Mapping — Deep Learning Model Trained Across Nine Satellite Datasets

Code, model weights, and evaluation resources for our paper accepted in:

**Springer Nature — Progress in Landslide Research and Technology, Vol. 5, 2026**
(Book series of the International Consortium on Landslides)

**Authors:** Yuvraj, J. P. Sahoo, G. Tiwari, S. K. Acharya
**Affiliations:** IIT Kanpur; NRSC, ISRO

---

## What this is

A single semantic segmentation model that detects landslides across satellite imagery from nine open-access datasets covering 30+ countries and six continents — without per-region retraining.

**Headline results:**
- Average F1 = 0.69 on six independent patch-based test sets (baseline: F1 = 0.07 → **744% improvement**)
- F1 = 0.61 on the GVLM benchmark spanning 17 unseen countries
- Best full-image result: F1 = 0.60 on Kupang, Indonesia (2018 Lombok earthquake, completely unseen during training)

## Architecture

**EfficientNet-B3 encoder** (ImageNet pretrained) → **ASPP bottleneck** (dilation rates 1, 3, 6, 12) → **UNet decoder** with skip connections → per-pixel sigmoid mask.

- Input: 128 × 128 × 3 patches (NIR + Red + NDVI for multispectral sensors, or standard RGB)
- Loss: 0.6 × Focal-Tversky + 0.4 × Dice (α = 0.65, β = 0.35, γ = 1.5)
- Optimizer: Adam, learning rate 1×10⁻⁴, cosine decay, batch size 32
- Trained on a single NVIDIA Tesla P100 GPU (Kaggle)

See `figures/fig1_architecture.png` for the full pipeline.

## Repository contents

landslide-mapping-2026/
├── notebooks/ Kaggle training and evaluation notebooks
├── figures/ Paper figures (Fig 1–4)
├── docs/ Accepted manuscript PDF
├── weights/ Instructions to download model weights (~321 MB)
├── requirements.txt Python dependencies
├── LICENSE MIT license
└── README.md This file

## Model weights

Trained model weights (`best_v8.keras`, 321 MB) are hosted on Google Drive due to GitHub's file-size limit:

**Download:** https://drive.google.com/file/d/1D3o0D228pCif5djsL5Av989OVvT13xfG/view?usp=sharing

Place the downloaded file in the `weights/` directory before running the evaluation notebook.

```python
import tensorflow as tf
model = tf.keras.models.load_model('weights/best_v8.keras')
```

## Datasets

We trained on nine open-access landslide datasets. Please cite the original sources if you use them:

- **Landslide4Sense** — Japan, India, Nepal, Taiwan (Sentinel-2)
- **HR-GLDD** — Global (RGBN)
- **Kerala 2018 monsoon inventory** — India (Hao et al., 2020, *Earth System Science Data*)
- **CAS** — 9 Chinese regions (Ji et al., 2020, *Landslides*)
- **Bijie** — China (Ji et al., 2020, *Landslides*)
- **LMHLD** — Brazil, Nepal, Italy, Japan
- **GLaD4CD** — Global Sentinel-2 pairs
- **GDCLD** — China (Guangdong, Taiwan, Gansu)
- **GVLM** — 17 regions across six continents (held out entirely from training)

The CAS dataset was sub-sampled to 15% to prevent Chinese-terrain bias. Kerala and all GVLM scenes were held out completely from training.

## Reproducing our results

1. Install dependencies:
pip install -r requirements.txt

2. Download the model weights from the Google Drive link above and place in `weights/`.

3. Download the datasets from their original sources listed above.

4. Open the notebook in `notebooks/` — it contains the full training and evaluation pipeline.

## Citation

If you use this work, please cite:
Yuvraj, Sahoo, J. P., Tiwari, G., & Acharya, S. K. (2026).
Global Landslide Inventory Mapping: A Deep Learning Model Trained Across Nine
Satellite Datasets. In Progress in Landslide Research and Technology (Vol. 5).
Springer Nature. [DOI to be added upon publication]

## Contact

- **Corresponding author:** Prof. J. P. Sahoo — jpsahoo@iitk.ac.in
- **Code / repo questions:** Yuvraj — yuvraj23@iitk.ac.in

## License

Code released under the **MIT License** (see `LICENSE`).
Model weights released under **CC BY 4.0**.

## Acknowledgments

This work was conducted at the Indian Institute of Technology Kanpur.
Compute resources were provided through Kaggle's free GPU access.
We thank the authors of Landslide4Sense, HR-GLDD, CAS, Bijie, LMHLD, GVLM, GLaD4CD, GDCLD, and the Kerala 2018 monsoon inventory datasets for making their data openly available.