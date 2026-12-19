"""Dataset loading, stratified splitting and image preparation."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

IMAGE_SIZE = 28


def normalize(images):
    """Convert uint8 Fashion-MNIST images to float32 NHWC tensors."""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 3 or images.shape[1:] != (28, 28):
        raise ValueError("Expected images of shape (N, 28, 28).")
    if images.size and (images.min() < 0 or images.max() > 255):
        raise ValueError("Expected pixels in the 0–255 range.")
    return images[..., None] / 255.0


def load_data(validation_fraction=0.1, seed=42, limit_train=None, limit_test=None):
    """Return train, validation, test; never train on the official test set."""
    from tensorflow.keras.datasets import fashion_mnist

    (x, y), (x_test, y_test) = fashion_mnist.load_data()
    if limit_train is not None:
        if limit_train < 200:
            raise ValueError("--limit-train must be at least 200.")
        if limit_train < len(x):
            x, _, y, _ = train_test_split(x, y, train_size=limit_train,
                random_state=seed, stratify=y)
    if limit_test is not None:
        if limit_test < 20:
            raise ValueError("--limit-test must be at least 20.")
        if limit_test < len(x_test):
            x_test, _, y_test, _ = train_test_split(x_test, y_test,
                train_size=limit_test, random_state=seed, stratify=y_test)
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=validation_fraction, stratify=y, random_state=seed
    )
    return ((normalize(x_train), y_train), (normalize(x_val), y_val),
            (normalize(x_test), y_test))


def preprocess_image(image, invert="auto"):
    """Prepare a single centered item on a plain background.

    Auto inversion estimates the background from border pixels. It is only
    a heuristic; real-world fashion photos are out of distribution.
    """
    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            image = opened.copy()
    if invert not in ("auto", "yes", "no"):
        raise ValueError("invert must be auto, yes or no.")
    image = ImageOps.exif_transpose(image).convert("RGBA")
    # Composite transparent artwork onto white before grayscale conversion.
    background = Image.new("RGBA", image.size, "white")
    gray = Image.alpha_composite(background, image).convert("L")
    gray.thumbnail((512, 512), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray)
    edge = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    if invert == "yes" or (invert == "auto" and np.median(edge) > 127):
        gray = ImageOps.invert(gray)
    arr = np.asarray(gray, dtype=np.uint8)
    threshold = max(18, int(arr.max() * 0.14))
    rows, cols = np.where(arr >= threshold)
    if not len(rows):
        raise ValueError("No visible foreground item found. Try a higher-contrast image.")
    cropped = gray.crop((int(cols.min()), int(rows.min()),
                         int(cols.max()) + 1, int(rows.max()) + 1))
    cropped.thumbnail((26, 26), Image.Resampling.LANCZOS)
    # thumbnail never enlarges small inputs: explicitly fit their largest side.
    scale = 26 / max(cropped.size)
    if scale > 1:
        cropped = cropped.resize(tuple(max(1, round(s * scale)) for s in cropped.size),
                                 Image.Resampling.BICUBIC)
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    canvas.paste(cropped, ((IMAGE_SIZE - cropped.width) // 2,
                           (IMAGE_SIZE - cropped.height) // 2))
    output = np.asarray(canvas, dtype=np.float32) / 255.0
    return output[None, ..., None]
