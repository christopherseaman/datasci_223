# Neural Networks: Optional Extensions

The core lesson compares two image classifiers on the same held-out rows. These extensions explore architectures or training questions beyond that comparison.

### Universal Approximation Theorem

One of the most profound aspects of neural networks: a feedforward network with a single hidden layer can approximate any continuous function, given sufficient neurons and appropriate activation functions.

![A neural network prediction changes as it learns a curve from samples](media/universal_approx.gif)

[Watch the approximation video](media/universal_approximation.mp4).

In practice, this means a sufficiently large network can learn to map any input to any output — classifying images, predicting patient outcomes, or translating languages. Here's the intuition: given enough neurons, the network can approximate the decision boundary between "cat" and "dog" (or any other categories) to arbitrary precision.

![](media/approximation.png)

Depth and width change what a network can represent and how efficiently it represents it. Compare architectures on a held-out validation set before drawing a conclusion about generalization.

### Recurrent Neural Networks (RNNs)

A recurrent model carries a state from one sequence position to the next. A blood pressure reading is just a number; a pixel is just a value. But some data has a meaningful **order** — a patient's vital signs over 24 hours, words in a clinical note, beats in an ECG trace. The order carries information, and ignoring it throws away signal. A blood pressure of 180 means something very different if the previous reading was 120 (sudden spike) versus 175 (stable-high).

RNNs maintain a **hidden state** that carries information from previous time steps, so the network can "remember" what it has seen.

![](media/rnn.png)

A basic RNN (`SimpleRNN`) processes sequences one step at a time, but struggles with long sequences — gradients vanish over many time steps. **LSTM** can reduce this problem with a gating mechanism that controls what information to keep, forget, and output. The optional ECG demo compares both on beats from one patient.

#### Long Short-Term Memory (LSTM)

**Three gates control information flow:**

1. **Forget Gate:** What information to discard from the cell state
2. **Input Gate:** What new information to store in the cell state
3. **Output Gate:** What information to output from the cell state

#### Reference Card: `LSTM`

| Component | Details |
|:---|:---|
| **Function** | `keras.layers.LSTM()` |
| **Purpose** | Process sequential data with long-term memory |
| **Key Parameters** | • `units`: Dimensionality of output space<br>• `return_sequences`: Return full sequence (`True`) or just last output (`False`)<br>• `dropout`: Fraction of units to drop for inputs<br>• `recurrent_dropout`: Fraction to drop for recurrent state |
| **Use Cases** | Time series forecasting, text generation, clinical sequence data |

![](media/LSTMvsGRU.png)

The internal architecture shows how LSTM's three gates (forget, input, output) and GRU's simpler two-gate design (reset, update) control information flow. GRU is faster to train with fewer parameters, while LSTM is more expressive for complex sequences:

![](media/lstmvsgru2.png)

#### Code Snippet: LSTM for Time Series

```python
from keras import Sequential
from keras.layers import LSTM, Dense, Dropout

# Classify ECG recordings: 140 time steps, 1 feature (voltage)
model = Sequential([
    LSTM(64, input_shape=(140, 1)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(5, activation='softmax')  # 5 heartbeat classes
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
```

### Embeddings

Neural networks need numeric inputs, but many real-world features are categorical — words, diagnosis codes, medication names. One-hot encoding works for a handful of categories, but a vocabulary of 10,000 words would produce 10,000-dimensional sparse vectors where each word is equally "distant" from every other word. That's wasteful and misses relationships: "aspirin" and "ibuprofen" should be closer together than "aspirin" and "stethoscope."

An **embedding layer** solves this by learning a compact, dense vector for each category. Instead of a 10,000-element one-hot vector, each word gets mapped to (say) a 64-dimensional vector — and the network learns those vectors during training so that similar items end up with similar representations. Embeddings are the standard first layer for any model that processes text or high-cardinality categorical data.

#### Reference Card: `Embedding`

| Component | Details |
|:---|:---|
| **Function** | `keras.layers.Embedding(input_dim, output_dim, input_length=None)` |
| **Purpose** | Map integer indices (e.g., word IDs) to dense vectors the network can learn from |
| **Key Parameters** | • `input_dim`: Size of the vocabulary (max integer index + 1)<br>• `output_dim`: Dimension of the dense embedding vectors<br>• `input_length`: Length of input sequences (required for downstream Dense layers) |
| **Output Shape** | (batch_size, input_length, output_dim) |
| **Use Cases** | Text inputs for LSTM/GRU, categorical features with many levels |

#### Code Snippet: Embedding + LSTM for Text Classification

```python
from keras import Sequential
from keras.layers import Embedding, LSTM, Dense

# Classify patient reviews as satisfied/unsatisfied
# Input: sequences of word IDs, padded to 200 tokens
model = Sequential([
    Embedding(input_dim=10000, output_dim=64, input_length=200),
    LSTM(64),
    Dense(1, activation='sigmoid')  # Output: probability between 0 and 1
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# The labels define the task — the architecture just defines the shape
# X_train: array of word ID sequences, shape (num_reviews, 200)
# y_train: array of 0s and 1s (unsatisfied/satisfied)
model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10)

# Predict on a new review (preprocessed to word IDs, padded to 200 tokens)
model.predict(new_review)  # e.g., 0.87 → 87% chance satisfied
```

### One LSTM cell update

Suppose the old cell state is 0.8, the forget gate returns 0.5, the input gate returns 0.25, and the candidate is −0.4. The updated state is `0.5 × 0.8 + 0.25 × (−0.4) = 0.3`. Sigmoid gates return fractions between zero and one. The tanh candidate can be positive or negative, so it can add to or subtract from the remembered state. The output gate scales the bounded value `tanh(0.3)` before exposing it as hidden state.

### Optional ECG5000 walkthrough

[Classifying heartbeats with SimpleRNN and LSTM](demo/03b_ecg_rnn.md) preserves the original exercise and source. Run from the demo directory with its requirements file and released ECG text files. The [original assignment NPZ](demo/ECG5000/ecg5000.npz) is kept here for readers who need the former input format. Each row is one aligned beat. The strip concatenates sampled beats, and every split comes from the same patient. Results describe within-patient classification. The model comparisons use different training recipes.

### Keras vs. PyTorch

So far we've used Keras for everything. But you'll encounter **PyTorch** in many tutorials, papers, and production systems. The core ideas are the same — layers, loss functions, optimizers, backpropagation — but the API style is different.

PyTorch offers a more explicit approach where you define the forward pass directly and write your own training loop. Here's a preview to see how the same model looks in both frameworks.

#### Code Snippet: PyTorch Model

```python
import torch
import torch.nn as nn

class SimpleNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

model = SimpleNN()
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training loop (explicit — you control every step)
for inputs, targets in train_loader:
    optimizer.zero_grad()
    loss = loss_fn(model(inputs), targets)
    loss.backward()
    optimizer.step()
```

> **Keras vs. PyTorch:** Keras provides high-level APIs (`model.fit()`) that handle the training loop for you. PyTorch gives you explicit control over every step. Both are widely used — Keras for rapid prototyping, PyTorch for research flexibility.

### Additional example

[Animal classifier walkthrough](demo/01a_which_animal.md) preserves the earlier cats, dogs, and pandas exercise. It uses separate image folders and a hosted checkpoint. Check overlapping images and class indices before using its scores as evidence of domain shift.

[Dense CIFAR-10 baseline](demo/02_cifar10_classify.md) and [CIFAR-10 CNN](demo/03a_cifar10_cnn.md) preserve the original RGB-image walkthroughs. The legacy CNN plot uses approximate Dense results. Use measurements from the same split if you repeat that comparison.

## Training options after the baseline

### Activation and optimizer alternatives

Tanh outputs values between −1 and 1 and can represent signed hidden responses. Leaky ReLU keeps a small slope for negative inputs. Use a sigmoid output with binary cross-entropy for a single binary label. Use softmax with sparse categorical cross-entropy for integer class IDs, or categorical cross-entropy with one-hot labels. A linear output and mean squared error are a starting point for predicting a continuous value. Compare these choices on common validation rows when more than one makes sense for the target.

Gradient descent uses a gradient to decide which direction to move the weights. The learning rate controls the size of the move. Mini-batch SGD uses a subset of training cases to estimate each gradient. Adam adapts the update for each parameter using recent gradients. Demo 2 uses Adam so the lecture can focus on validation and representation.

![Gradient descent illustration](media/gradient_descent.png)

### Regularization and callbacks

L1 penalizes absolute weight magnitudes, L2 penalizes squared magnitudes, and dropout randomly removes hidden activations while training. Validation curves help decide whether any of them improves the trained model. Keep the data split and compare one change at a time.

Use `EarlyStopping` to stop after several epochs without validation improvement. `ModelCheckpoint` can write the best saved model even if training is interrupted. Give the checkpoint a fresh path for each run.

```python
from keras.callbacks import EarlyStopping, ModelCheckpoint

callbacks = [
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
    ModelCheckpoint("best_digits.keras", monitor="val_loss", save_best_only=True),
]
history = model.fit(
    train_batches,
    validation_data=validation_batches,
    epochs=20,
    callbacks=callbacks,
)
```

Use `keras.models.load_model("best_digits.keras")` to load the saved architecture and weights. Keep the preprocessing and class order recorded beside it. If the validation set drove the choice, keep the test set for final reporting.
