"""Train the residual CNN and export its held-out test results."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--limit-train", type=int, default=None,
                        help="Optional training+validation subset for debugging")
    parser.add_argument("--limit-test", type=int, default=None,
                        help="Optional official test subset for debugging")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    import tensorflow as tf
    from tensorflow import keras
    from fashion_cnn.data import load_data
    from fashion_cnn.model import build_model, training_callbacks
    from fashion_cnn.metrics import evaluate_model, plot_history

    tf.keras.utils.set_random_seed(args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = load_data(
        seed=args.seed, limit_train=args.limit_train, limit_test=args.limit_test
    )
    model = build_model(args.learning_rate, args.seed)
    model.summary()
    with (out / "model_summary.txt").open("w", encoding="utf-8") as file:
        model.summary(print_fn=lambda line: print(line, file=file))
    history = model.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=args.epochs, batch_size=args.batch_size,
        callbacks=training_callbacks(out), verbose=1
    )
    plot_history(history.history, out / "training_curves.png")
    # Evaluate the best validation checkpoint, not the last epoch.
    best_model = keras.models.load_model(out / "fashion_cnn.keras", compile=False)
    metrics = evaluate_model(best_model, x_test, y_test, out, args.batch_size, {
        "seed": args.seed, "tensorflow_version": tf.__version__,
        "training_samples": int(len(x_train)), "validation_samples": int(len(x_val)),
        "epochs_completed": len(history.history["loss"]),
        "best_epoch": int(max(range(len(history.history["val_accuracy"])),
                              key=history.history["val_accuracy"].__getitem__) + 1),
        "subset_run": args.limit_train is not None or args.limit_test is not None,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    print(json.dumps(metrics, indent=2))
    print(f"Model and diagnostics saved to: {out.resolve()}")


if __name__ == "__main__":
    main()
