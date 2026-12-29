# Bonus. Inside a transformer

- [microGPT](https://karpathy.github.io/2026/02/12/microgpt/) implements token embeddings, attention, backpropagation, and training in Python. In the Week 07 notebook the 16 embedding dimensions split into four heads of four dimensions each.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) introduces the original encoder-decoder architecture, including cross-attention. An attention head scores a position's query against the keys of available positions, applies softmax, and blends their value vectors with those weights.
- Fine-tuning updates model weights using more training examples. Compare a frozen base model and the tuned model on the same held-out cases. A lower training loss measures fit to the training text. It gives no direct measure of factual accuracy on the held-out cases.
- At larger corpus sizes, vector indexes can accelerate nearest-neighbor search. Compare their returned IDs and measured latency with an exact search before choosing one.
