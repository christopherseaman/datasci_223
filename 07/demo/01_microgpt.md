---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.17.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Demo 1. What comes after ka?

Mina, the clinic's training coordinator, wants fictional names for a sandbox. Generate candidates from a tiny character model and check whether they already occur in its source list.

```python
%pip install -q matplotlib
```

## Load the tokenizer and checkpoint

The checkpoint already contains 1,000 training losses and the learned weights. The following cell makes no model service calls. The model implementation follows [microGPT](https://karpathy.github.io/2026/02/12/microgpt/).

```python
from pathlib import Path
from urllib.request import urlretrieve

root = Path.cwd()
if (root / "07/demo/input.txt").exists():
    root = root / "07/demo"
for filename in ("input.txt", "microgpt_model.json"):
    if not (root / filename).exists():
        urlretrieve(
            f"https://raw.githubusercontent.com/christopherseaman/datasci_223/main/07/demo/{filename}",
            root / filename,
        )
import math
import random
random.seed(42)


docs = (root / "input.txt").read_text().splitlines()
print(f"{len(docs):,} source names")
uchars = sorted(set(''.join(docs)))  # unique characters become token ids 0..n-1
BOS = len(uchars)  # special Beginning of Sequence token
vocab_size = len(uchars) + 1

print(f"vocab size: {vocab_size}")
print(f"characters: {''.join(uchars)}")
print(f"BOS token id: {BOS}")

# Tokenize a name
name = docs[0]
tokens = [BOS] + [uchars.index(ch) for ch in name] + [BOS]
print(f"\n'{name}' -> {tokens}")
print(f"decoded: {''.join(uchars[t] if t != BOS else '<BOS>' for t in tokens)}")
```

```python
class Value:
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, other): return Value(self.data**other, (self,), (other * self.data**(other-1),))
    def log(self): return Value(math.log(self.data), (self,), (1/self.data,))
    def exp(self): return Value(math.exp(self.data), (self,), (math.exp(self.data),))
    def relu(self): return Value(max(0, self.data), (self,), (float(self.data > 0),))
    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * other**-1
    def __rtruediv__(self, other): return other * self**-1

    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad

n_layer = 1       # number of transformer layers (GPT-2 uses 12-48)
n_embd = 16       # embedding dimension (GPT-2 uses 768-1600)
block_size = 16   # max context length (GPT-2 uses 1024)
n_head = 4        # attention heads (GPT-2 uses 12-25)
head_dim = n_embd // n_head

matrix = lambda nout, nin, std=0.08: [[Value(random.gauss(0, std)) for _ in range(nin)] for _ in range(nout)]

state_dict = {
    'wte': matrix(vocab_size, n_embd),      # token embeddings
    'wpe': matrix(block_size, n_embd),       # position embeddings
    'lm_head': matrix(vocab_size, n_embd),   # output projection
}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)  # query projection
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)  # key projection
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)  # value projection
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)  # output projection
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)  # expand
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)  # contract

params = [p for mat in state_dict.values() for row in mat for p in row]
print(f"num params: {len(params)}")
print(f"for comparison: GPT-2 has 124M params, GPT-3 has 175B")

def linear(x, w):
    return [sum(wi * xi for wi, xi in zip(wo, x)) for wo in w]

def softmax(logits):
    max_val = max(val.data for val in logits)
    exps = [(val - max_val).exp() for val in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm(x):
    ms = sum(xi * xi for xi in x) / len(x)
    scale = (ms + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def gpt(token_id, pos_id, keys, values):
    # 1. Embed: token + position
    tok_emb = state_dict['wte'][token_id]
    pos_emb = state_dict['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for li in range(n_layer):
        # 2a. Multi-head attention
        x_residual = x
        x = rmsnorm(x)
        q = linear(x, state_dict[f'layer{li}.attn_wq'])
        k = linear(x, state_dict[f'layer{li}.attn_wk'])
        v = linear(x, state_dict[f'layer{li}.attn_wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs+head_dim]
            k_h = [ki[hs:hs+head_dim] for ki in keys[li]]
            v_h = [vi[hs:hs+head_dim] for vi in values[li]]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / head_dim**0.5
                for t in range(len(k_h))
            ]
            attn_weights = softmax(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(head_dim)
            ]
            x_attn.extend(head_out)
        x = linear(x_attn, state_dict[f'layer{li}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]  # residual connection

        # 2b. MLP (feed-forward)
        x_residual = x
        x = rmsnorm(x)
        x = linear(x, state_dict[f'layer{li}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, state_dict[f'layer{li}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]  # residual connection

    # 3. Project to vocabulary
    logits = linear(x, state_dict['lm_head'])
    return logits

print("Model defined. Forward pass ready.")
import json

checkpoint = json.loads((root / "microgpt_model.json").read_text())
for weight_name, matrix_values in checkpoint["state_dict"].items():
    state_dict[weight_name] = [[Value(value) for value in row] for row in matrix_values]
```

## Compare probabilities before sampling

```python
import matplotlib.pyplot as plt

def next_token(prefix, temperature):
    if len(prefix) >= block_size or any(ch not in uchars for ch in prefix):
        raise ValueError("Use a shorter prefix containing only letters a through z.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Use a finite temperature above zero.")
    tokens = [BOS] + [uchars.index(ch) for ch in prefix]
    keys, values = [[] for _ in range(n_layer)], [[] for _ in range(n_layer)]
    for position, token in enumerate(tokens):
        logits = gpt(token, position, keys, values)
    return [p.data for p in softmax([value / temperature for value in logits])]

fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for ax, temperature in zip(axes, (0.2, 1.0)):
    probabilities = next_token("ka", temperature)
    leading = sorted(range(vocab_size), key=probabilities.__getitem__, reverse=True)[:5]
    ax.bar([((uchars + ["end"])[i]) for i in leading], [probabilities[i] for i in leading])
    ax.set(title=f"Temperature {temperature}", ylabel="Next-token probability", ylim=(0, 1))
    print(temperature, [(uchars[i] if i != BOS else "end", round(probabilities[i], 3)) for i in leading])
plt.show()
```

The same prefix leads with r in both panels. Choose the warmer setting if you want the first added letter to vary more. The bars show only the five most probable tokens.

```python
source_names = set(docs)

def complete(prefix, temperature):
    for _ in range(block_size - len(prefix)):
        probabilities = next_token(prefix, temperature)
        token = random.choices(range(vocab_size), weights=probabilities)[0]
        if token == BOS:
            break
        prefix += uchars[token]
    return prefix

for temperature in (0.2, 1.0):
    samples = [complete("ka", temperature) for _ in range(12)]
    print(temperature, samples)
    print(f"{len(set(samples))} distinct, {sum(name in source_names for name in samples)} source matches")
    print("Candidates absent from the source list:", sorted(set(samples) - source_names))

plt.plot(checkpoint["loss_history"], alpha=0.6)
plt.xlabel("Training step")
plt.ylabel("Training loss")
plt.show()
```

The loss curve describes training, while the duplicate count describes the generated list. Give Mina two distinct candidates absent from the source list. Explain why the model can repeat a name even when its training loss falls.
