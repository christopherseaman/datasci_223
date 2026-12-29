# Curriculum review

The [lecture-by-lecture review](refs/curriculum_review.md#lecture-by-lecture-review) indexes all eleven weekly sets. The [course review](refs/curriculum_review.md) also covers preparation from 217, grading, comic reuse and the open final project.

# Interactive demos

- [ ] Expand open data listings: aws open data, kaggle, huggingface, TF/Torch datasets, data.gov, data.sf.gov, data.ca.gov, physionet, data.ucsf.edu. Maybe FHIR example server?
- [ ] Adapt demos to open in Google Colab (add "Open in Colab" links to demo pages or lecture nav)
    - See ../datasci_217 demos for examples of working Colab links (lectures 03+ once jupyter notebooks are added)
    - Include output from previous execution so students can read without running
    - Remove/stub external dependencies (local files, API keys, etc.) so notebooks are self-contained
    - Demos that are scripts (not notebooks) could use a Pyodide-based embed (e.g., PyScript or a JS-fiddle-style Python runner) instead of Colab

---

# XKCD duplicate images across earlier lectures

The following xkcd comics are duplicated across earlier lectures (same file, same name, same content hash). Low priority — fix when revising those lectures.

| Comic                                     | Locations                |
| ----------------------------------------- | ------------------------ |
| `xkcd_machine_learning.png` (`50a207...`) | `02/media/`, `04/media/` |
| `xkcd_classification.png` (`bb7cbf...`)   | `01/media/`, `05/media/` |

Options: remove the copy from whichever lecture doesn't reference it, or swap one for a different comic.

---

Add sections to neural network lecture:

Two questions that I would have liked to address further from lecture:

# **What does adding layers (depth) vs neurons (breadth) do for a neural network?**

Depth creates compositional features while width adds more detectors/features at a single level.

- **Width** (more neurons per layer): universal approximation theorem says one wide hidden layer _can_ approximate any function, but may need exponentially many neurons. Easier to train (less vanishing gradient), but less parameter-efficient.
- **Depth** (more layers): learns hierarchical/compositional representations - each layer builds abstractions on the previous. More parameter-efficient for complex functions, but harder to train (vanishing gradients, need skip connections/BatchNorm/etc.).

Interactive resources:

- [**TensorFlow Playground**](https://playground.tensorflow.org/) - Add/remove hidden layers and neurons in real-time, watch decision boundaries evolve, and see how depth vs. width affects learning on toy 2D classification problems.
- [**ConvNetJS**](https://cs.stanford.edu/people/karpathy/convnetjs/) - Karpathy's older but still useful demos. Less polished UI but good for showing training dynamics.

# **LSTM: How does it work and why tanh instead of sigmoid or RelU?**

Short version: my diagram + explanation was not correct:

**"Standard" LSTM = 3 sigmoids (gates) + 1 tanh (candidate) + 1 tanh (on output c_t)**

An LSTM cell has three gates — **forget** (what to discard from cell state), **input** (what new info to store), and **output**(what to emit) — all controlled by sigmoids (0-1 = how much to pass). The cell state acts as a conveyor belt that carries information across time steps with minimal degradation, solving vanilla RNN's vanishing gradient problem.

**Why tanh specifically:**

- **Gates use sigmoid** (0-1 range) - they're _multipliers_, so you want a smooth switch between "block" and "pass"
- **Cell state update and output use tanh** (-1 to +1 range):
    - **Zero-centered outputs** prevent systematic bias in gradient updates (sigmoid outputs are always positive → gradients always same sign → inefficient zigzag optimization)
    - **Negative values matter** for representing "decrease" vs. "increase" in the cell state
    - **ReLU would be problematic** here: unbounded activations risk exploding cell states over many time steps, and dead neurons (negative inputs → zero forever) would permanently erase cell memory

**TL;DR -** sigmoid = gatekeeping (how much), tanh = content (what value, including negative).

Good resources:

- [\*\*Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) -\*\* Excellent diagrams showing data flow through gates
- [\*\*Visualizing memorization in RNNs](https://distill.pub/2019/memorization-in-rnns/) -\*\* Interactive exploration of what RNN/LSTM cells actually memorize
- [\*\*The Unreasonable Effectiveness of Recurrent Neural Networks](http://karpathy.github.io/2015/05/21/rnn-effectiveness/) -\*\* Karpathy blog post (it is always Karpathy) showing what LSTM's learn in practice
