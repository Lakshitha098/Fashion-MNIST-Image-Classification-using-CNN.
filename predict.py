"""Classify a single fashion image with the saved model."""
import argparse
from pathlib import Path

from fashion_cnn import CLASS_NAMES
from fashion_cnn.data import preprocess_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/fashion_cnn.keras"))
    parser.add_argument("--invert", choices=["auto", "yes", "no"], default="auto")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error("Model not found. Train with python train.py first.")
    import tensorflow as tf
    model = tf.keras.models.load_model(args.model, compile=False)
    image = preprocess_image(args.image, args.invert)
    probs = model.predict(image, verbose=0)[0]
    for index in probs.argsort()[-3:][::-1]:
        print(f"{CLASS_NAMES[index]:15s} {probs[index]:.2%}")
    print("Confidence is a model score, not a guarantee of correctness.")


if __name__ == "__main__":
    main()
