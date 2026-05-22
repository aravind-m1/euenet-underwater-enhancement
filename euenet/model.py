"""EUENET architecture (TensorFlow/Keras)."""

import numpy as np
import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras import layers, models
from tensorflow.keras.layers import DepthwiseConv2D

INPUT_SHAPE = (256, 256, 3)
BASE_FILTERS = [32, 64, 128, 256, 512]
DENSE_RATIO = 16
MEISM_SCALES = [3, 6]
DSLKM_KERNELS = [13, 9, 5]


def rdab(x, filters, name):
    p = layers.SeparableConv2D(
        filters, 3, padding="same", activation="relu",
        depthwise_initializer="he_normal",
        pointwise_initializer="he_normal",
        name=f"{name}_sep1",
    )(x)
    p = layers.SeparableConv2D(
        filters, 3, padding="same", activation="relu",
        depthwise_initializer="he_normal",
        pointwise_initializer="he_normal",
        name=f"{name}_sep2",
    )(p)
    p = layers.BatchNormalization()(p)

    g = layers.GlobalAveragePooling2D(name=f"{name}_gap")(p)
    g = layers.Dense(filters // 16, activation="relu", name=f"{name}_fc1")(g)
    g = layers.Dense(filters, activation="sigmoid", name=f"{name}_fc2")(g)
    g = layers.Reshape((1, 1, filters))(g)
    p = layers.Multiply(name=f"{name}_scale")([p, g])

    x = layers.Conv2D(filters, 1, padding="same", name=f"{name}_res")(x)
    out = layers.Add(name=f"{name}_add")([x, p])
    return layers.ReLU(name=f"{name}_relu")(out)


def sgfb(x, filters, name):
    proj = layers.Conv2D(filters, 1, padding="same", activation="relu", name=f"{name}_proj")(x)
    half = filters // 2
    a = layers.Lambda(lambda z: z[..., :half], name=f"{name}_split_a")(proj)
    b = layers.Lambda(lambda z: z[..., half : half + half], name=f"{name}_split_b")(proj)
    a = layers.SeparableConv2D(half, 3, padding="same", activation="relu", name=f"{name}_a_conv")(a)

    sobel_layer = DepthwiseConv2D(3, padding="same", use_bias=False, name=f"{name}_sobel_dw")
    s = sobel_layer(b)

    kx = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=np.float32)
    ky = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
    grad_kernel = np.sqrt(kx**2 + ky**2)
    km = np.zeros((3, 3, half, 1), dtype=np.float32)
    for c in range(half):
        km[:, :, c, 0] = grad_kernel
    try:
        sobel_layer.set_weights([km])
        sobel_layer.trainable = False
    except Exception:
        pass

    fused = layers.Concatenate(name=f"{name}_cat")([a, s])
    fused = layers.Conv2D(filters, 1, padding="same", activation="relu", name=f"{name}_fuse_conv")(fused)
    out = layers.Add(name=f"{name}_out_add")([proj, fused])
    return layers.Activation("relu", name=f"{name}_out_relu")(out)


def multi_scale_block(x, filters, name):
    c1 = layers.SeparableConv2D(filters // 2, 1, padding="same", activation="relu", name=f"{name}_1x1")(x)
    c3 = layers.SeparableConv2D(filters // 2, 3, padding="same", activation="relu", name=f"{name}_3x3")(x)
    c5 = layers.SeparableConv2D(filters // 2, 5, padding="same", activation="relu", name=f"{name}_5x5")(x)
    cat = layers.Concatenate(name=f"{name}_cat")([c1, c3, c5])
    return layers.Conv2D(filters, 1, padding="same", activation="relu", name=f"{name}_proj")(cat)


def dslkm(x, filters, name):
    branches = []
    for k in DSLKM_KERNELS:
        b = layers.SeparableConv2D(
            filters // len(DSLKM_KERNELS), k, padding="same", activation="relu",
            depth_multiplier=1, name=f"{name}_sep_k{k}",
        )(x)
        branches.append(b)

    g = layers.GlobalAveragePooling2D(name=f"{name}_glob_gap")(x)
    g = layers.Dense(max(4, filters // DENSE_RATIO), activation="relu", name=f"{name}_glob_fc")(g)
    g = layers.Dense(filters // len(DSLKM_KERNELS), activation="sigmoid", name=f"{name}_glob_fc2")(g)
    g = layers.Reshape((1, 1, filters // len(DSLKM_KERNELS)), name=f"{name}_glob_r")(g)

    gated_branches = []
    for i, b in enumerate(branches):
        gg = layers.Conv2D(
            K.int_shape(b)[-1], 1, padding="same", activation="sigmoid",
            name=f"{name}_glob_proj_{i}",
        )(g)
        gated_branches.append(layers.Multiply(name=f"{name}_mul_glob_{i}")([b, gg]))

    cat = layers.Concatenate(name=f"{name}_cat")(gated_branches)
    out = layers.Conv2D(filters, 1, padding="same", activation="relu", name=f"{name}_out_proj")(cat)

    u = layers.GlobalAveragePooling2D(name=f"{name}_att_gap")(out)
    u = layers.Dense(max(4, filters // DENSE_RATIO), activation="relu", name=f"{name}_att_fc1")(u)
    u = layers.Dense(filters, activation="sigmoid", name=f"{name}_att_fc2")(u)
    u = layers.Reshape((1, 1, filters))(u)
    return layers.Multiply(name=f"{name}_att_mul")([out, u])


def meism(inp, filters, name):
    proj_i = layers.Conv2D(filters, 1, padding="same", activation="relu", name=f"{name}_projI")(inp)
    feats = []
    for s in MEISM_SCALES:
        p = layers.SeparableConv2D(
            filters, 3, padding="same", activation="relu",
            depthwise_initializer="he_normal",
            pointwise_initializer="he_normal",
            name=f"{name}_sep_{s}",
        )(proj_i)
        smooth = DepthwiseConv2D(
            kernel_size=s, padding="same",
            depthwise_initializer="ones", use_bias=False, trainable=False,
            name=f"{name}_smooth_{s}",
        )(p)
        edge = layers.Subtract(name=f"{name}_edge_{s}")([p, smooth])
        enhanced = layers.Add(name=f"{name}_enh_{s}")([p, layers.Activation("relu")(edge)])
        feats.append(enhanced)

    fused = layers.Concatenate(name=f"{name}_fused")(feats)
    sel = layers.Conv2D(filters, 1, padding="same", activation="sigmoid", name=f"{name}_sel")(fused)
    gated = layers.Multiply(name=f"{name}_gated")([proj_i, sel])
    out = layers.Add(name=f"{name}_add")([proj_i, gated])
    return layers.SeparableConv2D(
        filters, 3, padding="same", activation="relu",
        depthwise_initializer="he_normal",
        pointwise_initializer="he_normal",
        name=f"{name}_out",
    )(out)


def build_model(input_shape=INPUT_SHAPE):
    inputs = layers.Input(shape=input_shape, name="input")
    f = BASE_FILTERS

    c1 = sgfb(inputs, f[0], "enc1_sgfb")
    c1 = rdab(c1, f[0], "enc1")
    p1 = layers.MaxPooling2D(2, name="pool1")(c1)

    c2 = sgfb(p1, f[1], "enc2_sgfb")
    c2 = rdab(c2, f[1], "enc2")
    p2 = layers.MaxPooling2D(2, name="pool2")(c2)

    c3 = sgfb(p2, f[2], "enc3_sgfb")
    c3 = rdab(c3, f[2], "enc3")
    p3 = layers.MaxPooling2D(2, name="pool3")(c3)

    c4 = sgfb(p3, f[3], "enc4_sgfb")
    c4 = rdab(c4, f[3], "enc4")
    p4 = layers.MaxPooling2D(2, name="pool4")(c4)

    ms = multi_scale_block(p4, f[4], name="bottleneck_ms")
    bn = dslkm(ms, f[4], "bottleneck_dslkm")

    u1 = layers.UpSampling2D(2, interpolation="bilinear", name="up1")(bn)
    u1 = layers.Concatenate(name="cat1")([u1, c4])
    c5 = meism(u1, f[3], "dec1_meism")
    c5 = rdab(c5, f[3], "dec1")

    u2 = layers.UpSampling2D(2, interpolation="bilinear", name="up2")(c5)
    u2 = layers.Concatenate(name="cat2")([u2, c3])
    c6 = meism(u2, f[2], "dec2_meism")
    c6 = rdab(c6, f[2], "dec2")

    u3 = layers.UpSampling2D(2, interpolation="bilinear", name="up3")(c6)
    u3 = layers.Concatenate(name="cat3")([u3, c2])
    c7 = meism(u3, f[1], "dec3_meism")
    c7 = rdab(c7, f[1], "dec3")

    u4 = layers.UpSampling2D(2, interpolation="bilinear", name="up4")(c7)
    u4 = layers.Concatenate(name="cat4")([u4, c1])
    c8 = meism(u4, f[0], "dec4_meism")
    c8 = rdab(c8, f[0], "dec4")

    outputs = layers.Conv2D(3, 1, activation="sigmoid", name="output")(c8)
    return models.Model(inputs, outputs, name="EUENet_Slimmed")


def ssim_l1_loss(y_true, y_pred):
    ssim_loss = 1 - tf.reduce_mean(tf.image.ssim(y_true, y_pred, max_val=1.0))
    l1_loss = tf.reduce_mean(tf.abs(y_true - y_pred))
    return 0.8 * l1_loss + 0.2 * ssim_loss
