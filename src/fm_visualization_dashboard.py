# In order to create dashboard, run the line given below in terminal:
# Replace 'filename.py' with the name of the Python file in which the code is written
"streamlit run 'filename.py'"

# IMPORT REQUIRED LIBRARIES AND MODULES
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from keras.models import load_model, Model
from keras.layers import Conv2D, Activation
import keras.backend as K
import tensorflow as tf
import segmentation_models as sm

# LIBRARY VERSIONS
'''
Numpy 1.24.3
Streamlit 1.27.2
Matplotlib 3.7.5
Keras 2.8.0
Tensorflow 2.8.0
Segmentation Models 1.0.1
'''

# METRICS & CUSTOM LOSS

# Dice Loss Function
def dsc(y_true, y_pred, smooth=1e-6):
    y_true_f = K.flatten(K.cast(y_true, 'float32'))
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)

def dice_loss(y_true, y_pred):
    return 1 - dsc(y_true, y_pred)

# Mattews Correlation Coefficient
def MCC(threshold=0.5):
    def mcc(y_true, y_pred):
        y_pred = tf.cast(y_pred > threshold, tf.float32)
        tp = K.sum(K.round(y_true * y_pred))
        tn = K.sum(K.round((1 - y_true) * (1 - y_pred)))
        fp = K.sum(K.round((1 - y_true) * y_pred))
        fn = K.sum(K.round(y_true * (1 - y_pred)))
        numerator = (tp * tn) - (fp * fn)
        denominator = K.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return numerator / (denominator + K.epsilon())
    return mcc

# True Positive, True Negative, False Positive, False Negative
def TP(y_true, y_pred): return K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
def TN(y_true, y_pred): return K.sum(K.round(K.clip((1 - y_true) * (1 - y_pred), 0, 1)))
def FP(y_true, y_pred): return K.sum(K.round(K.clip((1 - y_true) * y_pred, 0, 1)))
def FN(y_true, y_pred): return K.sum(K.round(K.clip(y_true * (1 - y_pred), 0, 1)))

# Metrics (Precision, Recall, F1 Score, IoU, MCC)
metrics = [TP, FP, TN, FN,
           sm.metrics.Precision(threshold=0.5),
           sm.metrics.Recall(threshold=0.5),
           sm.metrics.FScore(threshold=0.5, beta=1),
           sm.metrics.IOUScore(threshold=0.5),
           MCC(threshold=0.5)]

# CUSTOM OBJECTS DICTIONARY
customs = {
    'dice_loss': dice_loss,
    'TP': metrics[0], 'FP': metrics[1], 'TN': metrics[2], 'FN': metrics[3],
    'precision': metrics[4], 'recall': metrics[5],
    'f1-score': metrics[6], 'iou_score': metrics[7],
    'mcc': metrics[8]
}

# LOAD DATASETS
img_test = np.load("D:\Test_Img.npy")
diff_test = np.load("D:\Test_Diff.npy")
mask_test = np.load("D:\Test_Mask.npy")

# LOAD MODEL
unet_path = "D:\unet_model.h5"
unet = load_model(unet_path, custom_objects=customs)

# PREDICTION FUNCTION
@st.cache_data
def get_predictions(_model, data):
    preds = _model.predict(data, verbose=0)
    preds_bin = (preds > 0.5).astype(np.uint8)

    # Squeeze all axes with size 1 (safe squeeze)
    preds_squeezed = np.squeeze(preds_bin)

    return preds_squeezed


# GET PREDICTIONS
unet_preds = get_predictions(unet, diff_test)

# STREAMLIT UI
st.title("Feature Map Visualization Dashboard")    # Title
indices_Y = [3, 4, 8, 28, 29, 31, 41, 52]    # Images chosen for dashboard
sample_pos = st.selectbox("Select Sample Image Index", range(len(indices_Y)))    # Option to choose the image
sample_idx = indices_Y[sample_pos]

# Choose the datasets for the chosen sample
img_Y = img_test[sample_idx]
diff_Y = diff_test[sample_idx]
mask_Y = mask_test[sample_idx]
pred_Y = unet_preds[sample_idx]
input_sample = np.expand_dims(diff_Y, axis=0)

# PLOT IMAGE FUNCTION
def plot_image(img, title, cmap='gray'):
    fig, ax = plt.subplots()
    im = ax.imshow(img, cmap=cmap)
    ax.axis('off')
    ax.set_title(title, fontsize = 14)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    st.pyplot(fig)

# SHOW THE SAMPLE, MODEL PREDICTION, AND GROUND TRUTH FOR REFERENCE
st.markdown("### Reference Images")
ref1, ref2, ref3 = st.columns(3)
with ref1: plot_image(img_Y[:, :, 0], "Input Image")
with ref2: plot_image(mask_Y, "Ground Truth Mask")
with ref3: plot_image(pred_Y, "Model Prediction")

# VISUALIZATION OF FEATURE MAPS

# Find index positions of convolutional layers and activation layers in the model
conv_indices = [i for i, layer in enumerate(unet.layers) if isinstance(layer, Conv2D) and layer.kernel_size == (3, 3)]
act_indices = [i for i, layer in enumerate(unet.layers) if isinstance(layer, Activation)]

# Plot Convolution Feature Maps
col1, col2 = st.columns(2)
with col1:
    st.subheader("Convolution Layer")
    conv_layer_pos = st.slider("Select Conv Layer", 0, len(conv_indices) - 1, 0)
    conv_layer = Model(inputs=unet.input, outputs=unet.layers[conv_indices[conv_layer_pos]].output)
    conv_maps = conv_layer.predict(input_sample)
    ch = st.slider("Channel", 0, conv_maps.shape[-1] - 1, 0, key="conv_ch")
    plot_image(conv_maps[0, :, :, ch], f"Convolution Layer {conv_layer_pos}\nFeature Map {ch}", cmap='jet')

# Plot Activation Feature Maps
with col2:
    st.subheader("Activation Layer")
    act_layer_pos = st.slider("Select Activation Layer", 0, len(act_indices) - 1, 0)
    act_layer = Model(inputs=unet.input, outputs=unet.layers[act_indices[act_layer_pos]].output)
    act_maps = act_layer.predict(input_sample)
    ch = st.slider("Channel", 0, act_maps.shape[-1] - 1, 0, key="act_ch")
    plot_image(act_maps[0, :, :, ch], f"Activation Layer {act_layer_pos}\nFeature Map {ch}", cmap='jet')