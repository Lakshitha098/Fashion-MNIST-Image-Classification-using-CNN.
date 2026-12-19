"""Evaluation and diagnostic artifacts generated from actual inference."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from . import CLASS_NAMES

COLORS = ["#6654d9", "#139a91"]


def expected_calibration_error(probabilities, labels, n_bins=10):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for i, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        mask = (confidence >= low) & ((confidence < high) if i < n_bins - 1
                                     else (confidence <= high))
        count = int(mask.sum())
        if count:
            mean_conf, acc = float(confidence[mask].mean()), float(correct[mask].mean())
            ece += count / len(labels) * abs(mean_conf - acc)
            bins.append((mean_conf, acc, count))
    return float(ece), bins


def save_figure(fig, path):
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_history(history, destination):
    history = pd.DataFrame(history)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        ax.plot(history.index + 1, history[metric], color=COLORS[0], label="Train", lw=2)
        ax.plot(history.index + 1, history[f"val_{metric}"], color=COLORS[1],
                label="Validation", lw=2)
        ax.set(title=title, xlabel="Epoch", ylabel=title)
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, destination)


def evaluate_model(model, x, y, output_dir, batch_size=128, metadata=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(y)
    probs = model.predict(x, batch_size=batch_size, verbose=0)
    predictions = probs.argmax(axis=1)
    top3 = np.argsort(probs, axis=1)[:, -3:]
    cm = confusion_matrix(labels, predictions, labels=np.arange(10))
    report = classification_report(labels, predictions, labels=np.arange(10),
                                    target_names=CLASS_NAMES, output_dict=True,
                                    zero_division=0)
    ece, bins = expected_calibration_error(probs, labels)
    metrics = {
        "test_accuracy": float(accuracy_score(labels, predictions)),
        "test_top3_accuracy": float(np.mean(np.any(top3 == labels[:, None], axis=1))),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "expected_calibration_error": ece,
        "test_samples": int(len(labels)),
        "model_parameters": int(model.count_params()),
        **(metadata or {}),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report_df = pd.DataFrame(report).T
    report_df.to_csv(out / "classification_report.csv", index_label="class")
    np.save(out / "confusion_matrix.npy", cm)

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Purples")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set(xlabel="Predicted label", ylabel="True label", title="Confusion matrix")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > cm.max() * 0.5 else "#29243f")
    save_figure(fig, out / "confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    scores = report_df.loc[list(CLASS_NAMES), "f1-score"]
    ax.barh(CLASS_NAMES[::-1], scores.iloc[::-1], color=COLORS[0])
    ax.set(xlim=(0, 1), xlabel="F1-score", title="Class-level performance")
    ax.grid(axis="x", alpha=0.2)
    save_figure(fig, out / "per_class_f1.png")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#9ca3af", label="Perfect calibration")
    if bins:
        ax.scatter([b[0] for b in bins], [b[1] for b in bins],
                   s=[30 + 250 * b[2] / len(labels) for b in bins], color=COLORS[0],
                   label="Confidence bins")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean confidence",
           ylabel="Observed accuracy", title=f"Reliability diagram (ECE = {ece:.3f})")
    ax.legend(frameon=False)
    save_figure(fig, out / "calibration.png")

    incorrect = np.where(predictions != labels)[0]
    selected = incorrect[np.argsort(probs[incorrect].max(axis=1))[::-1]][:12]
    if len(selected):
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for ax in axes.flat:
            ax.axis("off")
        for ax, idx in zip(axes.flat, selected):
            ax.imshow(x[idx, :, :, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"True: {CLASS_NAMES[labels[idx]]}\n"
                         f"Pred: {CLASS_NAMES[predictions[idx]]} "
                         f"({probs[idx].max():.0%})", fontsize=9)
        fig.suptitle("Highest-confidence mistakes on the test set")
        fig.tight_layout()
        save_figure(fig, out / "errors.png")
    else:
        (out / "errors.png").unlink(missing_ok=True)
    return metrics
