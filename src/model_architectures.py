# DEFINE FUNCTIONS PARAMETERS, AND METRICES
import numpy as np
import keras.backend as K
import segmentation_models as sm
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, BatchNormalization, SpatialDropout2D, Activation, Multiply, Add
from keras.models import Model
from tensorflow.keras.optimizers import Adam

# VERSIONS OF THE LIBRARIES
'''
Numpy 1.24.3
Keras 2.8.0
Segmentation Models 1.0.1
Tensorflow 2.8.0
'''
# DEFINE IMPORTANT FUNCTIONS AND METRICS

# Dice Loss
def dsc(y_true, y_pred):
    smooth = 1.
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    score = (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)
    return score

def dice_loss(y_true, y_pred):
    loss = 1 - dsc(y_true, y_pred)
    return loss

loss = dice_loss

# Residual Block
def residual_block(x, filters):
    conv = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(x)
    bn = BatchNormalization()(conv)
    act = Activation('relu')(bn)
    
    conv = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act)
    bn = BatchNormalization()(conv)
    
    # Use a 1x1 convolution to match the number of filters for the skip connection
    if x.shape[-1] != bn.shape[-1]: x = Conv2D(filters, 1, padding = 'same', kernel_initializer = 'glorot_normal')(x)
    
    # Adding the skip connection (residual connection)
    skip = Add()([x, bn])
    
    act = Activation('relu')(skip)
    return act

# Attention Gate
def attention_gate(x, g, filters):
    theta_x = Conv2D(filters, kernel_size=1, strides=1, padding='same')(x)
    phi_g = Conv2D(filters, kernel_size=1, strides=1, padding='same')(g)
    add = Add()([theta_x, phi_g])
    act = BatchNormalization()(add)
    act = Activation('relu')(act)
    psi = Conv2D(1, kernel_size=1, strides=1, padding='same')(act)
    psi = Activation('sigmoid')(psi)
    return Multiply()([x, psi])


# MCC (Matthews Correlation Coefficient)
def MCC(y_true, y_pred):
    y_pred = K.round(y_pred)
    tp = K.sum(K.round(y_true * y_pred))
    tn = K.sum(K.round((1 - y_true) * (1 - y_pred)))
    fp = K.sum(K.round((1 - y_true) * y_pred))
    fn = K.sum(K.round(y_true * (1 - y_pred)))

    numerator = (tp * tn) - (fp * fn)
    denominator = K.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))

    return numerator / (denominator + K.epsilon())

# TP, FP, TN, FN Functions
def TP(y_true, y_pred):
    return K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))

def TN(y_true, y_pred):
    return K.sum(K.round(K.clip((1 - y_true) * (1 - y_pred), 0, 1)))

def FP(y_true, y_pred):
    return K.sum(K.round(K.clip((1 - y_true) * y_pred, 0, 1)))

def FN(y_true, y_pred):
    return K.sum(K.round(K.clip(y_true * (1 - y_pred), 0, 1)))


# Define the evaluation metrics - TP, FP, TN, FN,  Precision, Recall, FScore, IoU Score, MCC
metrics = [TP, FP, TN, FN, sm.metrics.Precision(threshold = 0.5), sm.metrics.Recall(threshold = 0.5), sm.metrics.FScore(threshold = 0.5, beta = 1), sm.metrics.IOUScore(threshold = 0.5), MCC]
metric_names = ['Loss', 'TP', 'FP', 'TN', 'FN', 'Precision', 'Recall', 'F1 Score', 'IoU Score', 'MCC']

# U-NET ARCHITECTURE
def unet(input_shape, filters, lr):
    inputs = Input(input_shape)
    
    # Encoder 1
    conv1 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(inputs)
    bn1 = BatchNormalization()(conv1)
    act1 = Activation('relu')(bn1)
    conv1 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act1)
    bn1 = BatchNormalization()(conv1)
    act1 = Activation('relu')(bn1)
    drop1 = SpatialDropout2D(0.3)(act1)
    pool1 = MaxPooling2D(pool_size = (2, 2))(drop1)

    # Encoder 2
    conv2 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(pool1)
    bn2 = BatchNormalization()(conv2)
    act2 = Activation('relu')(bn2)
    conv2 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act2)
    bn2 = BatchNormalization()(conv2)
    act2 = Activation('relu')(bn2)
    drop2 = SpatialDropout2D(0.3)(act2)
    pool2 = MaxPooling2D(pool_size = (2, 2))(drop2)

    # Encoder 3
    conv3 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(pool2)
    bn3 = BatchNormalization()(conv3)
    act3 = Activation('relu')(bn3)
    conv3 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act3)
    bn3 = BatchNormalization()(conv3)
    act3 = Activation('relu')(bn3)
    drop3 = SpatialDropout2D(0.3)(act3)
    pool3 = MaxPooling2D(pool_size = (2, 2))(drop3)

    # Bottleneck
    conv4 = Conv2D(filters * 8, 3, padding = 'same', kernel_initializer = 'glorot_normal')(pool3)
    bn4 = BatchNormalization()(conv4)
    act4 = Activation('relu')(bn4)
    conv4 = Conv2D(filters * 8, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act4)
    bn4 = BatchNormalization()(conv4)
    act4 = Activation('relu')(bn4)
    drop4 = SpatialDropout2D(0.3)(act4)

    # Decoder 1
    up5 = Conv2D(filters * 4, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop4))
    merge5 = concatenate([conv3, up5], axis = 3)
    conv5 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(merge5)
    bn5 = BatchNormalization()(conv5)
    act5 = Activation('relu')(bn5)
    conv5 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act5)
    bn5 = BatchNormalization()(conv5)
    act5 = Activation('relu')(bn5)
    drop5 = SpatialDropout2D(0.3)(act5)

    # Decoder 2
    up6 = Conv2D(filters * 2, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop5))
    merge6 = concatenate([conv2, up6], axis = 3)
    conv6 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(merge6)
    bn6 = BatchNormalization()(conv6)
    act6 = Activation('relu')(bn6)
    conv6 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act6)
    bn6 = BatchNormalization()(conv6)
    act6 = Activation('relu')(bn6)
    drop6 = SpatialDropout2D(0.3)(act6)

    # Decoder 3
    up7 = Conv2D(filters, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop6))
    merge7 = concatenate([conv1, up7], axis = 3)
    conv7 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(merge7)
    bn7 = BatchNormalization()(conv7)
    act7 = Activation('relu')(bn7)
    conv7 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act7)
    bn7 = BatchNormalization()(conv7)
    act7 = Activation('relu')(bn7)
    drop7 = SpatialDropout2D(0.3)(act7)

    # Output Layer
    conv8 = Conv2D(1, 1, activation = 'sigmoid')(drop7)

    # Model compilation
    model = Model(inputs, conv8)
    model.compile(optimizer = Adam(learning_rate = lr), loss = dice_loss, metrics = metrics)
    
    return model

# ATTENTION U-NET ARCHITECTURE
def attnunet(input_shape, filters, lr):
    inputs = Input(input_shape)
    
    # Encoder 1
    conv1 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(inputs)
    bn1 = BatchNormalization()(conv1)
    act1 = Activation('relu')(bn1)
    conv1 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act1)
    bn1 = BatchNormalization()(conv1)
    act1 = Activation('relu')(bn1)
    drop1 = SpatialDropout2D(0.3)(act1)
    pool1 = MaxPooling2D(pool_size = (2, 2))(drop1)

    # Encoder 2
    conv2 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(pool1)
    bn2 = BatchNormalization()(conv2)
    act2 = Activation('relu')(bn2)
    conv2 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act2)
    bn2 = BatchNormalization()(conv2)
    act2 = Activation('relu')(bn2)
    drop2 = SpatialDropout2D(0.3)(act2)
    pool2 = MaxPooling2D(pool_size = (2, 2))(drop2)

    # Encoder 3
    conv3 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(pool2)
    bn3 = BatchNormalization()(conv3)
    act3 = Activation('relu')(bn3)
    conv3 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act3)
    bn3 = BatchNormalization()(conv3)
    act3 = Activation('relu')(bn3)
    drop3 = SpatialDropout2D(0.3)(act3)
    pool3 = MaxPooling2D(pool_size = (2, 2))(drop3)

    # Bottleneck
    conv4 = Conv2D(filters * 8, 3, padding = 'same', kernel_initializer = 'glorot_normal')(pool3)
    bn4 = BatchNormalization()(conv4)
    act4 = Activation('relu')(bn4)
    conv4 = Conv2D(filters * 8, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act4)
    bn4 = BatchNormalization()(conv4)
    act4 = Activation('relu')(bn4)
    drop4 = SpatialDropout2D(0.3)(act4)

    # Decoder 1
    up5 = Conv2D(filters * 4, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop4))
    att3 = attention_gate(act3, up5, filters * 4)
    merge5 = concatenate([att3, up5], axis = 3)
    conv5 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(merge5)
    bn5 = BatchNormalization()(conv5)
    act5 = Activation('relu')(bn5)
    conv5 = Conv2D(filters * 4, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act5)
    bn5 = BatchNormalization()(conv5)
    act5 = Activation('relu')(bn5)
    drop5 = SpatialDropout2D(0.3)(act5)

    # Decoder 2
    up6 = Conv2D(filters * 2, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop5))
    att2 = attention_gate(act2, up6, filters * 2)
    merge6 = concatenate([att2, up6], axis = 3)
    conv6 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(merge6)
    bn6 = BatchNormalization()(conv6)
    act6 = Activation('relu')(bn6)
    conv6 = Conv2D(filters * 2, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act6)
    bn6 = BatchNormalization()(conv6)
    act6 = Activation('relu')(bn6)
    drop6 = SpatialDropout2D(0.3)(act6)

    # Decoder 3
    up7 = Conv2D(filters, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop6))
    att1 = attention_gate(act1, up7, filters)
    merge7 = concatenate([att1, up7], axis = 3)
    conv7 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(merge7)
    bn7 = BatchNormalization()(conv7)
    act7 = Activation('relu')(bn7)
    conv7 = Conv2D(filters, 3, padding = 'same', kernel_initializer = 'glorot_normal')(act7)
    bn7 = BatchNormalization()(conv7)
    act7 = Activation('relu')(bn7)
    drop7 = SpatialDropout2D(0.3)(act7)

    # Output Layer
    conv8 = Conv2D(1, 1, activation = 'sigmoid')(drop7)

    # Model compilation
    model = Model(inputs, conv8)
    model.compile(optimizer = Adam(learning_rate = lr), loss = dice_loss, metrics = metrics)

    return model

# RESU-NET ARCHITECTURE
def resunet(input_shape, filters, lr):
    inputs = Input(input_shape)
    
    # Encoder 1
    conv1 = residual_block(inputs, filters)
    drop1 = SpatialDropout2D(0.3)(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(drop1)

    # Encoder 2
    conv2 = residual_block(pool1, filters * 2)
    drop2 = SpatialDropout2D(0.3)(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(drop2)

    # Encoder 3
    conv3 = residual_block(pool2, filters * 4)
    drop3 = SpatialDropout2D(0.3)(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(drop3)
    
    # Bottleneck
    conv4 = residual_block(pool3, filters * 8)
    drop4 = SpatialDropout2D(0.3)(conv4)

    # Decoder 1
    up5 = Conv2D(filters * 4, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop4))
    merge5 = concatenate([conv3, up5], axis = 3)
    conv5 = residual_block(merge5, filters * 4)
    drop5 = SpatialDropout2D(0.3)(conv5)

    # Decoder 2
    up6 = Conv2D(filters * 2, 2, activation = 'relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop5))
    merge6 = concatenate([conv2, up6], axis = 3)
    conv6 = residual_block(merge6, filters * 2)
    drop6 = SpatialDropout2D(0.3)(conv6)

    # Decoder 3
    up7 = Conv2D(filters, 2, activation='relu', padding = 'same', kernel_initializer = 'glorot_normal')(UpSampling2D(size = (2, 2))(drop6))
    merge7 = concatenate([conv1, up7], axis=3)
    conv7 = residual_block(merge7, filters)
    drop7 = SpatialDropout2D(0.3)(conv7)

    # Output Layer
    conv8 = Conv2D(1, 1, activation = 'sigmoid')(drop7)

    # Model compilation
    model = Model(inputs, conv8)
    model.compile(optimizer = Adam(learning_rate = lr), loss = dice_loss, metrics = metrics)
    
    return model

# ATTENTION RESU-NET ARCHITECTURE
def attnresunet(input_shape, filters, lr):
    inputs = Input(input_shape)

    # Encoder 1
    conv1 = residual_block(inputs, filters)
    drop1 = SpatialDropout2D(0.3)(conv1)
    pool1 = MaxPooling2D(pool_size=(2, 2))(drop1)

    # Encoder 2
    conv2 = residual_block(pool1, filters * 2)
    drop2 = SpatialDropout2D(0.3)(conv2)
    pool2 = MaxPooling2D(pool_size=(2, 2))(drop2)

    # Encoder 3
    conv3 = residual_block(pool2, filters * 4)
    drop3 = SpatialDropout2D(0.3)(conv3)
    pool3 = MaxPooling2D(pool_size=(2, 2))(drop3)

    #Bottleneck
    conv4 = residual_block(pool3, filters * 8)
    drop4 = SpatialDropout2D(0.3)(conv4)

    # Decoder 1
    up5 = Conv2D(filters * 4, 2, activation='relu', padding='same', kernel_initializer='glorot_normal')(UpSampling2D(size=(2, 2))(drop4))
    attn3 = attention_gate(conv3, up5, filters * 4)
    merge5 = concatenate([attn3, up5], axis=3)
    conv5 = residual_block(merge5, filters * 4)
    drop5 = SpatialDropout2D(0.3)(conv5)

    # Decoder 2
    up6 = Conv2D(filters * 2, 2, activation='relu', padding='same', kernel_initializer='glorot_normal')(UpSampling2D(size=(2, 2))(drop5))
    attn2 = attention_gate(conv2, up6, filters * 2)
    merge6 = concatenate([attn2, up6], axis=3)
    conv6 = residual_block(merge6, filters * 2)
    drop6 = SpatialDropout2D(0.3)(conv6)

    # Decoder 3
    up7 = Conv2D(filters, 2, activation='relu', padding='same', kernel_initializer='glorot_normal')(UpSampling2D(size=(2, 2))(drop6))
    attn1 = attention_gate(conv1, up7, filters)
    merge7 = concatenate([attn1, up7], axis=3)
    conv7 = residual_block(merge7, filters)
    drop7 = SpatialDropout2D(0.3)(conv7)

    # Output Layer
    conv8 = Conv2D(1, 1, activation='sigmoid')(drop7)

    # Model Compilation
    model = Model(inputs, conv8)
    model.compile(optimizer=Adam(learning_rate=lr), loss=dice_loss, metrics=metrics)

    return model