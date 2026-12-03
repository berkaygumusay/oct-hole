"""Convolutional encoder-decoders used in the OCT notebook experiments."""

from tensorflow import keras
from tensorflow.keras import layers


def build_model(variant="compact", input_shape=(256, 256, 3)):
    """Build a sigmoid U-Net from the archived convolutional architectures."""
    if variant == "batchnorm":
        return _build_batchnorm_unet(input_shape)

    if variant == "compact":
        widths = (16, 32, 64, 128, 256)
        dropout = (0.1, 0.1, 0.2, 0.2, 0.3)
    elif variant == "wide":
        widths = (64, 128, 256, 512, 1024)
        dropout = (0, 0, 0, 0.5, 0.5)
    else:
        raise ValueError("Model variant must be compact, wide, or batchnorm.")

    inputs = keras.Input(shape=input_shape)
    x = layers.Rescaling(1 / 255)(inputs) if variant == "compact" else inputs
    skips = []
    for level, (filters, rate) in enumerate(zip(widths, dropout)):
        x = _conv_pair(x, filters, rate, dropout_between=variant == "compact")
        if level < len(widths) - 1:
            skips.append(x)
            x = layers.MaxPooling2D(pool_size=2)(x)

    for level in reversed(range(len(skips))):
        filters = widths[level]
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([x, skips[level]])
        x = _conv_pair(
            x, filters, dropout[level] if variant == "compact" else 0,
            dropout_between=variant == "compact",
        )

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name=f"unet_{variant}")
    learning_rate = 1e-3 if variant == "compact" else 1e-4
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="binary_crossentropy")
    return model


def _conv_pair(x, filters, dropout, *, dropout_between):
    conv = layers.Conv2D
    kwargs = {"activation": "relu", "padding": "same", "kernel_initializer": "he_normal"}
    x = conv(filters, 3, **kwargs)(x)
    if dropout and dropout_between:
        x = layers.Dropout(dropout)(x)
    x = conv(filters, 3, **kwargs)(x)
    if dropout and not dropout_between:
        x = layers.Dropout(dropout)(x)
    return x


def _build_batchnorm_unet(input_shape):
    inputs = keras.Input(shape=input_shape)
    skips = []
    x = inputs
    for filters in (32, 64, 128, 256, 512):
        x = _batchnorm_pair(x, filters)
        skips.append(x)
        x = layers.MaxPooling2D(pool_size=2, strides=2)(x)

    x = _batchnorm_pair(x, 1024)
    for filters, skip in zip((512, 256, 128, 64, 32), reversed(skips)):
        x = layers.Conv2DTranspose(filters, 2, strides=2, padding="same")(x)
        x = layers.Concatenate()([skip, x])
        x = layers.Activation("relu")(layers.BatchNormalization()(x))
        x = _batchnorm_pair(x, filters)

    outputs = layers.Conv2D(1, 1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name="unet_batchnorm")
    model.compile(optimizer=keras.optimizers.Adam(), loss="binary_crossentropy")
    return model


def _batchnorm_pair(x, filters):
    for _ in range(2):
        x = layers.Conv2D(filters, 3, padding="same")(x)
        x = layers.Activation("relu")(layers.BatchNormalization()(x))
    return x
