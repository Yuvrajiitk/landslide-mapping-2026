# Model Weights

The trained model weights (`best_v8.keras`, ~321 MB) exceed GitHub's file size limit and are hosted on Google Drive.

**Download link:**
https://drive.google.com/file/d/1D3o0D228pCif5djsL5Av989OVvT13xfG/view?usp=sharing

Place the downloaded `best_v8.keras` file in this directory before running the evaluation notebook.

## Usage

```python
import tensorflow as tf
model = tf.keras.models.load_model('weights/best_v8.keras')
```

## Model details

- Architecture: EfficientNet-B3 encoder + ASPP bottleneck + UNet decoder
- Trained on 9 open-access landslide datasets (30+ countries, 6 continents)
- Achieves average F1 = 0.69 on patch evaluation, F1 = 0.60 on Kupang, Indonesia (full-image, unseen)
- License: CC BY 4.0