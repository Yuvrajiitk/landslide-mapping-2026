# IMPORT REQUIRED MODULES AND LIBRARIES
import os
import numpy as np
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam
# ────────────────────────────────────────────────────────────────
# U-Net Model Architecture (copied from Landslide_UNet_Demo.ipynb)
# ────────────────────────────────────────────────────────────────

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, BatchNormalization, Activation, MaxPooling2D
from tensorflow.keras.layers import UpSampling2D, concatenate, SpatialDropout2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import backend as K

def dice_loss(y_true, y_pred):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return 1 - (2. * intersection + 1) / (K.sum(y_true_f) + K.sum(y_pred_f) + 1)

metrics = ['accuracy']  # you can add more later, e.g. Precision, Recall, IoU

def unet(input_shape, filters, lr):
    inputs = Input(input_shape)

    # Encoder: Downsampling
    conv1 = Conv2D(filters, 3, padding='same', kernel_initializer='glorot_normal')(inputs)
    bn1 = BatchNormalization()(conv1)
    act1 = Activation('relu')(bn1)
    conv1 = Conv2D(filters, 3, padding='same', kernel_initializer='glorot_normal')(act1)
    bn1 = BatchNormalization()(conv1)
    act1 = Activation('relu')(bn1)
    drop1 = SpatialDropout2D(0.3)(act1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(drop1)

    conv2 = Conv2D(filters * 2, 3, padding='same', kernel_initializer='glorot_normal')(pool1)
    bn2 = BatchNormalization()(conv2)
    act2 = Activation('relu')(bn2)
    conv2 = Conv2D(filters * 2, 3, padding='same', kernel_initializer='glorot_normal')(act2)
    bn2 = BatchNormalization()(conv2)
    act2 = Activation('relu')(bn2)
    drop2 = SpatialDropout2D(0.3)(act2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(drop2)

    conv3 = Conv2D(filters * 4, 3, padding='same', kernel_initializer='glorot_normal')(pool2)
    bn3 = BatchNormalization()(conv3)
    act3 = Activation('relu')(bn3)
    conv3 = Conv2D(filters * 4, 3, padding='same', kernel_initializer='glorot_normal')(act3)
    bn3 = BatchNormalization()(conv3)
    act3 = Activation('relu')(bn3)
    drop3 = SpatialDropout2D(0.3)(act3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(drop3)

    # Bottleneck
    conv4 = Conv2D(filters * 8, 3, padding='same', kernel_initializer='glorot_normal')(pool3)
    bn4 = BatchNormalization()(conv4)
    act4 = Activation('relu')(bn4)
    conv4 = Conv2D(filters * 8, 3, padding='same', kernel_initializer='glorot_normal')(act4)
    bn4 = BatchNormalization()(conv4)
    act4 = Activation('relu')(bn4)
    drop4 = SpatialDropout2D(0.3)(act4)

    # Decoder: Upsampling
    up5 = Conv2D(filters * 4, 2, activation='relu', padding='same', kernel_initializer='glorot_normal')(UpSampling2D(size=(2, 2))(drop4))
    merge5 = concatenate([conv3, up5], axis=3)
    conv5 = Conv2D(filters * 4, 3, padding='same', kernel_initializer='glorot_normal')(merge5)
    bn5 = BatchNormalization()(conv5)
    act5 = Activation('relu')(bn5)
    conv5 = Conv2D(filters * 4, 3, padding='same', kernel_initializer='glorot_normal')(act5)
    bn5 = BatchNormalization()(conv5)
    act5 = Activation('relu')(bn5)
    drop5 = SpatialDropout2D(0.3)(act5)

    up6 = Conv2D(filters * 2, 2, activation='relu', padding='same', kernel_initializer='glorot_normal')(UpSampling2D(size=(2, 2))(drop5))
    merge6 = concatenate([conv2, up6], axis=3)
    conv6 = Conv2D(filters * 2, 3, padding='same', kernel_initializer='glorot_normal')(merge6)
    bn6 = BatchNormalization()(conv6)
    act6 = Activation('relu')(bn6)
    conv6 = Conv2D(filters * 2, 3, padding='same', kernel_initializer='glorot_normal')(act6)
    bn6 = BatchNormalization()(conv6)
    act6 = Activation('relu')(bn6)
    drop6 = SpatialDropout2D(0.3)(act6)

    up7 = Conv2D(filters, 2, activation='relu', padding='same', kernel_initializer='glorot_normal')(UpSampling2D(size=(2, 2))(drop6))
    merge7 = concatenate([conv1, up7], axis=3)
    conv7 = Conv2D(filters, 3, padding='same', kernel_initializer='glorot_normal')(merge7)
    bn7 = BatchNormalization()(conv7)
    act7 = Activation('relu')(bn7)
    conv7 = Conv2D(filters, 3, padding='same', kernel_initializer='glorot_normal')(act7)
    bn7 = BatchNormalization()(conv7)
    act7 = Activation('relu')(bn7)
    drop7 = SpatialDropout2D(0.3)(act7)

    # Output Layer
    conv8 = Conv2D(1, 1, activation='sigmoid')(drop7)

    # Model compilation
    model = Model(inputs, conv8)
    model.compile(optimizer=Adam(learning_rate=lr), loss=dice_loss, metrics=metrics)

    return model

# LIBRARY VERSIONS
'''
Numpy 1.24.3
Keras 2.8.0
Tensorflow 2.8.0
'''

### INITIAL TRAINING ###

# READ DATASETS

# HR-GLDD Datasets
X_train_hr = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/hr_gldd/trainX.npy")
Y_train_hr = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/hr_gldd/trainY.npy")
X_val_hr   = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/hr_gldd/valX.npy")
Y_val_hr   = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/hr_gldd/valY.npy")
X_test_hr  = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/hr_gldd/testX.npy")
Y_test_hr  = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/hr_gldd/testY.npy")

# Datasets prepared from the study area for testing
X_test     = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Test_Img.npy")
Y_test     = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Test_Mask.npy")

# Merge HR-GLDD dataset
X_train = np.concatenate([X_train_hr, X_val_hr, X_test_hr], axis = 0)
Y_train = np.concatenate([Y_train_hr, Y_val_hr, Y_test_hr], axis = 0)

# DEFINE PARAMETERS

# Size of the sample input images
input_shape = (128, 128, 4)

# Number of filters (Chosen by the researcher)
filters = [16]

# Learning rates (Chosen by the researcher)
learning_rates = [0.001]

# Batch sizes (Chosen by the researcher)
batch_sizes = [32]

# No. of initial layers frozen during transfer learning phase (Chosen by the researcher, should be less than the total number of trainable layers in the model)
freeze_count = [30]

# LOOP OVER THE PARAMETER COMBINATIONS AND TRAIN THE MODEL FOR 10 EPOCHS

# loop over all the filters in the filter list
for filter in filters:
  # loop over the learning rates
  for lr in learning_rates:
    # loop over all batch sizes in batch_size list
    for batch in batch_sizes:
      
      # Define the path to save the weight of the model
      weight_file = f"models/unet_filters_{filter}_batch_{batch}_lr_{lr}.hdf5"
      if not os.path.exists(weight_file):
        
        print('_______________________________________________________________________________')
        print('Filters: ', filter)
        print('Learning rate: ', lr)
        print('Batch size: ', batch)

        # Load the model (Architecture, libraries, and functions for all 4 models given in Appendix B)
        model = unet(filters = filter, lr = lr, input_shape = input_shape)

        # Save the models only when validation loss decrease
        model_checkpoint = ModelCheckpoint(weight_file, monitor = 'val_loss', mode = 'min', verbose = 0, save_best_only = True, save_weights_only = True)

        # fit the model with 20% of the dataset was used as validation
        history = model.fit(X_train, Y_train, batch_size = batch, epochs = 3, validation_split = 0.2, callbacks = [model_checkpoint], verbose = 1)

### TRANSFER LEARNING ###

# READ TRAINING & TESTING DATASETS (Created from the study area)
# Img - Post-Event Images, Diff -  Temporal Difference Layers
img_train  = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Train_Img.npy")
diff_train = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Train_Diff.npy")
mask_train = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Train_Mask.npy")
img_test   = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Test_Img.npy")
diff_test  = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Test_Diff.npy")
mask_test  = np.load("C:/Users/DELL/Desktop/Landslide_Model/data/kerala/Digitized_200/Test_Mask.npy")

# LOAD THE MODEL WITH BEST WEIGHTS FROM INITIAL TRAINING (Evaluated using Metrics)
best_weights_path = "models/unet_filters_16_batch_32_lr_0.001.hdf5"    # Path of the best model weights from initial training

# Load model with the best weights (Model Architecture given in Appendix B)
# Filters should be same as that of the model weight from initial training with best performance. In this case, 16 filters gave best performance
unet_best = unet(filters = 16, lr = 0.001, input_shape = input_shape)
unet_best.load_weights(best_weights_path)

# Print the number of trainable layers in the model (freeze_count values should be less than this value)
total_layers = len(unet_best.layers)
trainable_layers = sum([1 for layer in unet_best.layers if layer.trainable])
print('Total number of layers:', total_layers)
print('Number of trainable layers:', trainable_layers)

# LOOP THROUGH EACH COMBINATION OF PARAMETERS AND TRAIN THE MODEL FOR 10 EPOCHS
for count in freeze_count:    # No. of layers to freeze
    for lr in learning_rates:    # Learning rate
        for batch in batch_sizes:    # Batch Size
            
            # Define the path to save model weights
            weight_file = f"models/UNET_layers_{count}_batch_{batch}_lr_{lr}.hdf5"
            if not os.path.exists(weight_file):
                
                # Print the current parameter
                print('_______________________________________________________________________________')
                print('Layers:', count)
                print('Learning rate:', lr)
                print('Batch size:', batch)

                # Freeze the initial layers of the model
                for i, layer in enumerate(unet_best.layers):
                    if i < count: layer.trainable = False
                    else: layer.trainable = True

                # Compile the model (Loss function and metrics given in Appendix B)
                unet_best.compile(optimizer = Adam(learning_rate = lr), loss = dice_loss, metrics = metrics)

                # Save model checkpoints
                model_checkpoint = ModelCheckpoint(weight_file, monitor = 'val_loss', mode = 'min', verbose = 0, save_best_only = True, save_weights_only = True)

                # Train the model
                history = unet_best.fit(diff_train, mask_train, validation_split = 0.2, batch_size = batch, epochs = 3, callbacks = [model_checkpoint], verbose = 1)

# LOAD BEST FINAL WEIGHTS AND SAVE THE FULL MODEL
# Replace '26' with the actual best freeze_count from your training logs (or check saved .hdf5 files)
best_final_weights_path = "models/UNET_layers_30_batch_32_lr_0.001.hdf5"

# Load the weights into the existing unet_best model (from transfer learning)
unet_best.load_weights(best_final_weights_path)

# Now save the full model (architecture + weights + optimizer state)
unet_best.save("models/unet_model_final.h5")