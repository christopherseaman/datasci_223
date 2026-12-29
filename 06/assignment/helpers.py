"""Load a shared digits split and handle training and report exports."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

OUTPUT = Path("output")


def load_data():
    images, labels = load_digits(return_X_y=True)
    images = (images.reshape(-1, 8, 8, 1) / 16).astype("float32")
    indices = np.arange(len(labels))
    development, test_indices = train_test_split(
        indices, test_size=0.20, random_state=42, stratify=labels,
    )
    train_indices, val_indices = train_test_split(
        development, test_size=0.25, random_state=42, stratify=labels[development],
    )
    return images, labels, train_indices, val_indices, test_indices


def fit_classifier(model, images, labels, train_indices, val_indices):
    import tensorflow as tf
    from tensorflow import keras

    def batches(indices, shuffle=False):
        data = tf.data.Dataset.from_tensor_slices((images[indices], labels[indices]))
        if shuffle:
            data = data.shuffle(len(indices), seed=42)
        options = tf.data.Options()
        options.threading.private_threadpool_size = 1
        return data.batch(32).with_options(options)

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    return model.fit(
        batches(train_indices, shuffle=True), validation_data=batches(val_indices),
        epochs=18, callbacks=[stop], shuffle=False, verbose=0,
    ).history


def write_results(name, truth, predicted):
    OUTPUT.mkdir(exist_ok=True)
    summary = {
        "accuracy": float(accuracy_score(truth, predicted)),
        "confusion_matrix": confusion_matrix(truth, predicted, labels=np.arange(10)).tolist(),
    }
    (OUTPUT / f"{name}_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def plot_validation(dense_history, cnn_history):
    OUTPUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3))
    for name, history in [("Dense", dense_history), ("CNN", cnn_history)]:
        line, = ax.plot(history["val_loss"], label=name)
        epoch = int(np.argmin(history["val_loss"]))
        ax.scatter(epoch, history["val_loss"][epoch], color=line.get_color())
    ax.set(xlabel="Epoch (zero-based)", ylabel="Validation loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_loss.png", dpi=140)
    plt.show()


def plot_errors(images, predictions, true_label, wrong_label):
    """Show images that either classifier assigned to the chosen wrong class."""
    examples = predictions.loc[
        (predictions["true_label"] == true_label)
        & ((predictions["dense_label"] == wrong_label) | (predictions["cnn_label"] == wrong_label))
    ].head(6)
    if examples.empty:
        raise ValueError("Choose a true/wrong label pair present in the predictions.")
    fig, axes = plt.subplots(1, len(examples), squeeze=False, figsize=(2.2 * len(examples), 2.7))
    for ax, row in zip(axes.flat, examples.itertuples(index=False)):
        ax.imshow(images[row.test_index, :, :, 0], cmap="gray")
        ax.set_title(f"Truth {row.true_label}\nDense {row.dense_label}, CNN {row.cnn_label}")
        ax.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig(OUTPUT / "confused_pair.png", dpi=140)
    plt.show()
