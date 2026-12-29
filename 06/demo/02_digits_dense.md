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

# Train a Dense baseline on handwritten digits

Run the cells from top to bottom. The dataset is included with scikit-learn.


```python
# Keras 3.16 cannot save this model with the NumPy 1.x used by TensorFlow 2.16.
%pip install -q 'tensorflow>=2.16,<2.22' 'keras<3.16' 'scikit-learn==1.6.1' matplotlib pandas
```


Nadia, the analyst reviewing the scanner pilot, asks for a baseline and the reason you chose its training epoch. Begin with 8×8 grayscale digits and reuse the Week 05 evaluation workflow.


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
fig, axes = plt.subplots(2, 5, figsize=(9, 4))
for n, ax in enumerate(axes.flat):
    index = train_indices[labels[train_indices] == n][0]
    ax.imshow(images[index, :, :, 0], cmap="gray")
    ax.set(title=str(n), xticks=[], yticks=[])
plt.show()
print("Training pixel range:", images[train_indices].min(), images[train_indices].max())
```


Checkpoint: there are 1,077 training images, 360 validation images, and 360 test images. Each batch keeps height, width, and a grayscale channel until Flatten.


```python
dense = keras.Sequential([
    keras.Input(shape=(8, 8, 1)),
    layers.Flatten(),
    layers.Dense(48, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax"),
], name="Dense")
dense.summary()
```


The ten softmax outputs are class probabilities. The sparse loss uses integer class labels. Keep the epoch with the lowest validation loss.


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
history = fit_classifier(dense)
```



```python
fig, axes = plt.subplots(1, 2, figsize=(9, 3))
for ax, name in zip(axes, ["loss", "accuracy"]):
    ax.plot(history[name], label="Training")
    ax.plot(history["val_" + name], label="Validation")
    ax.set(xlabel="Epoch (zero-based)", ylabel=name.capitalize())
    ax.legend()
best_epoch = np.argmin(history["val_loss"])
axes[0].axvline(best_epoch, color="gray", linestyle=":")
print("Lowest validation loss at epoch:", best_epoch)
plt.tight_layout()
plt.show()
```


Checkpoint. The marked epoch supplies the restored weights. Save the baseline to `dense_digits.keras`. Demo 3 rebuilds this baseline in its own kernel before scoring the test set.


```python
dense.save("dense_digits.keras")
validation_probabilities = dense(images[val_indices[:3]], training=False).numpy()
print("Probability sums:", validation_probabilities.sum(axis=1))
print("Predicted labels:", validation_probabilities.argmax(axis=1))
print("True labels:", labels[val_indices[:3]])
```

