"""Residual CNN architecture and training callbacks."""
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def residual_block(x, filters, name):
    """Two Conv-BN stages plus a learned projection when channels differ."""
    skip = x
    if x.shape[-1] != filters:
        skip = layers.Conv2D(filters, 1, padding="same", use_bias=False,
                             name=f"{name}_projection")(skip)
        skip = layers.BatchNormalization(name=f"{name}_proj_bn")(skip)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_conv1")(x)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.Activation("relu", name=f"{name}_relu1")(x)
    x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name=f"{name}_conv2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.Add(name=f"{name}_add")([skip, x])
    return layers.Activation("relu", name=f"{name}_out")(x)


def build_model(learning_rate=1e-3, seed=42):
    inputs = keras.Input(shape=(28, 28, 1), name="fashion_image")
    augmentation = keras.Sequential([
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomTranslation(0.07, 0.07, fill_mode="constant", seed=seed + 1),
        layers.RandomRotation(0.055, fill_mode="constant", seed=seed + 2),
        layers.RandomZoom(0.08, fill_mode="constant", seed=seed + 3),
    ], name="augmentation")
    x = augmentation(inputs)
    x = layers.Conv2D(32, 3, padding="same", use_bias=False,
                      kernel_initializer="he_normal", name="stem_conv")(x)
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.Activation("relu", name="stem_relu")(x)
    for filters, rate, name in [(32, 0.10, "res1"), (64, 0.20, "res2")]:
        x = residual_block(x, filters, name)
        x = layers.MaxPooling2D(name=f"{name}_pool")(x)
        x = layers.SpatialDropout2D(rate, name=f"{name}_drop")(x)
    x = residual_block(x, 128, "res3")
    x = layers.Conv2D(128, 3, padding="same", use_bias=False,
                      name="gradcam_conv")(x)
    x = layers.BatchNormalization(name="final_bn")(x)
    x = layers.Activation("relu", name="gradcam_features")(x)
    x = layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(1e-4),
                     name="classifier_hidden")(x)
    x = layers.Dropout(0.35, seed=seed + 4, name="classifier_dropout")(x)
    logits = layers.Dense(10, name="logits")(x)
    outputs = layers.Activation("softmax", name="probabilities")(logits)
    model = keras.Model(inputs, outputs, name="FashionResidualCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[
            keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
            keras.metrics.SparseTopKCategoricalAccuracy(k=3, name="top3_accuracy")
        ],
    )
    return model


def training_callbacks(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        keras.callbacks.ModelCheckpoint(str(output_dir / "fashion_cnn.keras"),
                                        monitor="val_accuracy", mode="max",
                                        save_best_only=True, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max",
                                       patience=8, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=3, min_lr=1e-6, verbose=1),
        keras.callbacks.CSVLogger(str(output_dir / "training_log.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]


def gradcam(model, image, class_id=None):
    """Grad-CAM using pre-softmax logits for a selected class."""
    grad_model = keras.Model(model.inputs, [
        model.get_layer("gradcam_features").output,
        model.get_layer("logits").output
    ])
    image = tf.convert_to_tensor(image, dtype=tf.float32)
    with tf.GradientTape() as tape:
        features, logits = grad_model(image, training=False)
        if class_id is None:
            class_id = int(tf.argmax(logits[0]))
        score = logits[:, class_id]
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    heatmap = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))
    heatmap = tf.math.divide_no_nan(heatmap, tf.reduce_max(heatmap, axis=(1, 2),
                                                         keepdims=True))
    return heatmap[0].numpy()
