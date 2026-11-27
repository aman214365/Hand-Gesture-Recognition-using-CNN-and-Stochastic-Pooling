import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from data_utils import load_image_paths, make_splits, build_dataset
from model import build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def plot_history(history, output_path, title):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.history["accuracy"], label="Training")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history.history["loss"], label="Training")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_experiment(pooling, train_ds, val_ds, test_ds, class_names,
                   epochs, output_dir):
    print(f"\n{'=' * 18} {pooling.upper()} POOLING {'=' * 18}")
    model = build_model(num_classes=len(class_names), pooling=pooling)
    model.summary()

    model_path = output_dir / f"{pooling}_pooling_model.keras"
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path), monitor="val_loss",
            save_best_only=True
        ),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=epochs,
        callbacks=callbacks, verbose=1
    )
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    y_true = np.concatenate([y.numpy() for _, y in test_ds], axis=0)
    probabilities = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        xticks_rotation=45, cmap="Blues", values_format="d"
    )
    plt.title(f"{pooling.title()} Pooling - Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / f"{pooling}_confusion_matrix.png", dpi=150)
    plt.close()

    plot_history(
        history, output_dir / f"{pooling}_training_curves.png",
        f"{pooling.title()} Pooling"
    )

    result = {
        "pooling": pooling,
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "classification_report": report,
        "model_path": str(model_path),
    }
    with open(output_dir / f"{pooling}_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{pooling.title()} pooling test accuracy: {test_accuracy:.4f}")
    print(classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    ))
    return result


def main():
    parser = argparse.ArgumentParser(description="Train hand gesture CNN models.")
    parser.add_argument("--data_dir", required=True,
                        help="Path to LeapGestRecog dataset root")
    parser.add_argument("--pooling", choices=["max", "stochastic", "both"],
                        default="both")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", default="outputs")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch_size must be positive integers")

    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths, labels, class_names = load_image_paths(args.data_dir)
    print(f"Found {len(paths)} images across {len(class_names)} classes:")
    for name in class_names:
        print(f"  {name}: {int(np.sum(labels == name))}")

    train, val, test = make_splits(paths, labels, seed=args.seed)
    class_to_index = {name: i for i, name in enumerate(class_names)}
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = train, val, test

    train_ds = build_dataset(x_train, y_train, class_to_index,
                             batch_size=args.batch_size, training=True,
                             seed=args.seed)
    val_ds = build_dataset(x_val, y_val, class_to_index,
                           batch_size=args.batch_size)
    test_ds = build_dataset(x_test, y_test, class_to_index,
                            batch_size=args.batch_size)

    with open(output_dir / "class_names.json", "w") as f:
        json.dump(class_names, f, indent=2)

    poolings = ["max", "stochastic"] if args.pooling == "both" else [args.pooling]
    results = []
    for pooling in poolings:
        results.append(run_experiment(
            pooling, train_ds, val_ds, test_ds, class_names,
            args.epochs, output_dir
        ))

    with open(output_dir / "comparison.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nExperiment complete. Results and trained models are in:", output_dir)


if __name__ == "__main__":
    main()
