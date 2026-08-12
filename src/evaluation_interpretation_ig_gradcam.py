
# ────────────────────────────────────────────────────────────────
# CUSTOM LOSS AND METRICS (required for loading the model)
# ────────────────────────────────────────────────────────────────
def dice_loss(y_true, y_pred):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + 1) / (K.sum(y_true_f) + K.sum(y_pred_f) + 1)

# Manual TP/FP/TN/FN (since sm.metrics does not have them directly)
def TP(y_true, y_pred):
    y_pred_pos = K.round(y_pred)
    y_pos = K.round(y_true)
    return K.sum(y_pos * y_pred_pos)

def FP(y_true, y_pred):
    y_pred_pos = K.round(y_pred)
    y_neg = 1 - K.round(y_true)
    return K.sum(y_neg * y_pred_pos)

def TN(y_true, y_pred):
    y_pred_neg = 1 - K.round(y_pred)
    y_neg = 1 - K.round(y_true)
    return K.sum(y_neg * y_pred_neg)

def FN(y_true, y_pred):
    y_pred_neg = 1 - K.round(y_pred)
    y_pos = K.round(y_true)
    return K.sum(y_pos * y_pred_neg)

# Custom objects dictionary (only real metrics from sm + your custom ones)
customs = {
    'dice_loss': dice_loss,
    'precision': sm.metrics.Precision(threshold=0.5),
    'recall': sm.metrics.Recall(threshold=0.5),
    'f1-score': sm.metrics.FScore(threshold=0.5, beta=1),
    'iou_score': sm.metrics.IOUScore(threshold=0.5),
    'TP': TP,
    'FP': FP,
    'TN': TN,
    'FN': FN,
}

# ────────────────────────────────────────────────────────────────
# READ TESTING DATASETS (your real paths)
# ────────────────────────────────────────────────────────────────
img_test   = np.load("data/kerala/Digitized_200/Test_Img.npy")
diff_test  = np.load("data/kerala/Digitized_200/Test_Diff.npy")
mask_test  = np.load("data/kerala/Digitized_200/Test_Mask.npy")

# ────────────────────────────────────────────────────────────────
# LOAD YOUR TRAINED MODEL (only one model)
# ────────────────────────────────────────────────────────────────
model_path = r"models/unet_model_final.h5"  # ← change if your file name is different
model = load_model(model_path, custom_objects=customs)

# ────────────────────────────────────────────────────────────────
# QUANTITATIVE EVALUATION (metrics on test set)
# ────────────────────────────────────────────────────────────────
results = model.evaluate(diff_test, mask_test)
print("Evaluation results (loss, precision, recall, f1-score, iou_score, etc.):", results)

# ────────────────────────────────────────────────────────────────
# MAKE PREDICTIONS
# ────────────────────────────────────────────────────────────────
unet_preds_list = []

for i in range(diff_test.shape[0]):
    pred_ = model.predict(np.expand_dims(diff_test[i], axis=0), verbose=0)
    pred = (pred_ > 0.5).astype(np.uint8)
    unet_preds_list.append(pred)

unet_preds = np.squeeze(np.stack(unet_preds_list), axis=1)

# ────────────────────────────────────────────────────────────────
# INTEGRATED GRADIENTS (IG)
# ────────────────────────────────────────────────────────────────
explainer = IG()

ig_maps = np.zeros((diff_test.shape[0], 128, 128, 1))

for i in range(diff_test.shape[0]):
    x_input = np.expand_dims(diff_test[i], axis=0)
    y_output = np.expand_dims(unet_preds[i], axis=0)

    # Compute IG map for class 1 (landslide)
    grid = explainer.explain(validation_data=(x_input, y_output), model=model, class_index=1)

    ig_maps[i] = np.expand_dims(grid, axis=2)

# Band influence weights
band_weights_list = []
valid_sample_indices = []

for i in range(len(diff_test)):
    if np.sum(ig_maps[i]) == 0:
        continue

    band_weights = []
    for band in range(4):
        influence = diff_test[i, :, :, band] * ig_maps[i]
        band_weights.append(np.sum(np.abs(influence)))

    band_weights = np.array(band_weights)
    total = band_weights.sum()
    normalized_weights = band_weights / total if total > 0 else band_weights

    band_weights_list.append(normalized_weights)
    valid_sample_indices.append(i)

print("Number of valid samples for IG:", len(valid_sample_indices))

# IG Bar Chart
if band_weights_list:
    band_weights_array = np.array(band_weights_list)
    bands = ['Blue', 'Green', 'Red', 'NIR']
    mean_weights = band_weights_array.mean(axis=0)
    print("Mean Band Importance (Blue, Green, Red, NIR):", mean_weights / mean_weights.sum())

    plt.bar(bands, mean_weights)
    plt.title("Mean Band Importance via Integrated Gradients")
    plt.ylabel("Normalized Importance")
    plt.show()

# ────────────────────────────────────────────────────────────────
# GRAD-CAM (example for one sample)
# ────────────────────────────────────────────────────────────────
def grad_cam(model, x_input, class_index=0, layer_name='conv2d_15'):
    selected_layer = model.get_layer(layer_name)
    grad_model = tf.keras.models.Model(
        [model.inputs], [selected_layer.output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(x_input)
        class_channel = predictions[:, class_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    conv_outputs = conv_outputs[0].numpy()
    pooled_grads = pooled_grads.numpy()
    for i in range(pooled_grads.shape[-1]):
        conv_outputs[:, :, i] *= pooled_grads[i]
    heatmap = np.mean(conv_outputs, axis=-1)
    heatmap = np.maximum(heatmap, 0)
    if np.max(heatmap) != 0:
        heatmap /= np.max(heatmap)
    return heatmap

# Example: Grad-CAM on first test sample
sample_input = np.expand_dims(diff_test[0], axis=0)
heatmap = grad_cam(model, sample_input, class_index=0, layer_name='conv2d_15')  # change layer_name if needed

plt.imshow(heatmap, cmap='jet')
plt.title("Grad-CAM Saliency Map (first test sample)")
plt.colorbar()
plt.show()