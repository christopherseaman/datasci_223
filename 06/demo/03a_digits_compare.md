---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Compare frozen Dense and CNN predictions

Run the cells from top to bottom. The dataset is included with scikit-learn.


```python
%pip install -q 'tensorflow>=2.16,<2.22' 'scikit-learn==1.6.1' matplotlib pandas
```


Nadia asks which scanner errors changed when the model kept local pixel neighborhoods. This notebook rebuilds both candidates on the same splits, so it runs without any files from Demo 2.


```python
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from keras import layers

keras.utils.set_random_seed(42)
```



```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

images, labels = load_digits(return_X_y=True)
images = (images.reshape(-1, 8, 8, 1) / 16).astype("float32")
indices = np.arange(len(labels))
development, test_indices = train_test_split(
    indices, test_size=0.20, random_state=42, stratify=labels,
)
train_indices, val_indices = train_test_split(
    development, test_size=0.25, random_state=42, stratify=labels[development],
)
print("Train / validation / test:", len(train_indices), len(val_indices), len(test_indices))
assert len(set(train_indices) | set(val_indices) | set(test_indices)) == len(labels)
```



```python
from matplotlib.patches import Rectangle

sample = images[train_indices[0], :, :, 0]
fig, axes = plt.subplots(1, 3, figsize=(9, 3))
axes[0].imshow(sample, cmap="gray")
axes[0].set_title("8×8 pixels")
axes[1].imshow(sample.reshape(1, -1), aspect="auto", cmap="gray")
axes[1].set_title("64 flattened values")
axes[2].imshow(sample, cmap="gray")
axes[2].add_patch(Rectangle((1.5, 1.5), 3, 3, fill=False, edgecolor="orange", linewidth=2))
axes[2].set_title("A local filter window")
for ax in axes:
    ax.set(xticks=[], yticks=[])
fig.tight_layout()
fig.savefig("digits_patch.png", dpi=140)
plt.show()
```


Checkpoint: the CNN filter uses the same weights at each position. A Dense layer assigns separate weights to each input position.


```python
dense = keras.Sequential([
    keras.Input(shape=(8, 8, 1)),
    layers.Flatten(),
    layers.Dense(48, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax"),
], name="Dense")
```



```python
cnn = keras.Sequential([
    keras.Input(shape=(8, 8, 1)),
    layers.Conv2D(12, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.Flatten(),
    layers.Dense(10, activation="softmax"),
], name="CNN")
```



```python
import tensorflow as tf

def batches(indices, shuffle=False):
    data = tf.data.Dataset.from_tensor_slices((images[indices], labels[indices]))
    if shuffle:
        data = data.shuffle(len(indices), seed=42)
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1
    return data.batch(32).with_options(options)

def fit_classifier(model):
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True,
    )
    return model.fit(
        batches(train_indices, shuffle=True), validation_data=batches(val_indices),
        epochs=18, callbacks=[stop], shuffle=False, verbose=0,
    ).history
```



```python
for model in (dense, cnn):
    history = fit_classifier(model)
    loss = history["val_loss"]
    best_epoch = np.argmin(loss)
    line, = plt.plot(loss, label=model.name)
    plt.scatter(best_epoch, loss[best_epoch], color=line.get_color())
    print(model.name, model.count_params(), "parameters; selected epoch", best_epoch)
plt.xlabel("Epoch (zero-based)")
plt.ylabel("Validation loss")
plt.legend()
plt.show()
```


Freeze the selected weights for both models. Use the same test rows in the same order, then compare their errors.


```python
from pathlib import Path

import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score

predictions = pd.DataFrame({"test_index": test_indices, "true_label": labels[test_indices]})
for model in (dense, cnn):
    predicted = model(images[test_indices], training=False).numpy().argmax(axis=1)
    predictions[model.name.lower() + "_label"] = predicted
    print(model.name, "accuracy:", round(accuracy_score(predictions["true_label"], predicted), 3))
    ConfusionMatrixDisplay.from_predictions(predictions["true_label"], predicted, labels=np.arange(10), cmap="Blues")
    plt.title(model.name)
    plt.show()
assert predictions["test_index"].is_unique
predictions.to_csv("held_out_predictions.csv", index=False)
display(predictions.head())
```


The CSV covers all 360 test rows. Nadia wants to examine true 8s reported as 1s. Count that error for each model. The gallery can show an image when either model makes this mistake.


```python
truth, wrong = 8, 1
actual_eight = predictions["true_label"] == truth
dense_error = actual_eight & (predictions["dense_label"] == wrong)
cnn_error = actual_eight & (predictions["cnn_label"] == wrong)
print(f"True {truth} predicted as {wrong}: Dense {dense_error.sum()}, CNN {cnn_error.sum()}")

examples = predictions.loc[dense_error | cnn_error].head(6)
if not examples.empty:
    fig, axes = plt.subplots(1, len(examples), squeeze=False, figsize=(2.1 * len(examples), 2.7))
    for ax, row in zip(axes.flat, examples.itertuples(index=False)):
        ax.imshow(images[row.test_index, :, :, 0], cmap="gray")
        ax.set_title(f"Truth {row.true_label}\nDense {row.dense_label}, CNN {row.cnn_label}")
        ax.set(xticks=[], yticks=[])
    fig.tight_layout()
    fig.savefig("confused_pair.png", dpi=140)
    plt.show()
```


Checkpoint. Point to a stroke or gap in the examples and name both predictions. Give Nadia the error counts for this pair and the total number of true 8s. If both counts are zero, choose another off-diagonal pair to inspect. Use a fresh holdout to evaluate later changes.
