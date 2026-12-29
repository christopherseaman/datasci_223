# DataSci 223 lecture review

Keep the current teaching order. The strongest changes would let students see an answer change when they alter a join, a threshold, a model input or a study design. Most of the examples needed to do that are already here.

These recommendations refer to the lecture sources at `dc54a61`. Three or four reviewers considered each lecture separately, in teaching order. Each review covers strengths, gaps, sequence, length and current practice. Demos and assignments are outside this review.

## Where to start

| Lecture | Keep | First proposed change | Prose words | Fenced lines |
| --- | --- | --- | ---: | ---: |
| [01 · Debugging](01.md) | YAML, tests and debugger screenshots | Trace a height in centimetres into a function expecting metres. Catch the silent error with a regression test. | 1,102 | 241 |
| [02 · Polars](02.md) | The laptop memory problem | Show how a join turns two readings and three visits into six rows before discussing speed. | 1,775 | 315 |
| [03 · SQL](03.md) | The reference cards and Python connection | Compare a membership test and a join when one patient has two qualifying labs. | 1,195 | 249 |
| [04 · Text analysis](04.md) | The clinical notes and term heatmap | Show how removing a rare word makes a denial the best match for “chest pain.” | 1,734 | 308 |
| [05 · Classification](05.md) | The four ROC scores and model survey | Move a threshold and count reviews, missed cases and false alarms before introducing formulas. | 2,853 | 207 |
| [06 · Neural networks](06.md) | The weather parable, curves and misclassified digits | Trace one batch in PyTorch. Mention TensorFlow and Keras briefly. | 2,754 | 177 |
| [07 · Transformers](07.md) | Attention, search and prompting | Correct the attention weights. Compare retrieval methods on the same notes. | 2,176 | 107 |
| [08 · LLM applications](08.md) | Literature search and the agent loop | Compare a fixed search with a bounded agent. Show who supplies evidence and controls each action. | 2,180 | 191 |
| [09 · Vision](09.md) | Transfer learning, boxes and masks | Group images by patient before splitting. Separate training augmentation from evaluation. | 3,081 | 224 |
| [10 · Experiments](10.md) | The guest lecture and launch decision | Restore the confounding table and upgrade rates from the deck. Choose a test from the design. | 1,982 | 10 |
| [11 · Visualization](11.md) | The clinic audit | Show the denominators behind the weekly points and use the chart to choose a site. | 874 | 13 |

Prose estimates exclude headings, pipe tables, standalone images and fenced blocks. Fenced lines include examples, diagrams and output. The guest slide deck sits outside these counts. SQL has 1,244 source lines including 261 lines of tables. Vision has 828 lines and over twice as much prose. The burden of each section matters more than a uniform length target.

## What students can carry forward

**01 through 03.** DataSci 217 introduced notebook state, environments, grouping, joins and memory use. Begin each new tool with a familiar question. Which input failed? What does one row represent? Did the result keep everyone who qualified? Put the expected result beside the method call.

**04 through 09.** A search result can mention a symptom that the patient denies. The same example can distinguish a useful feature, a correct label, a relevant document and a supported answer. Lecture 07 explains what the model sees. Lecture 08 explains how the application selects that context, checks a response and decides whether to act. Compare fine tuning when the same kind of error persists across representative cases.

DataSci 224 covers [neural networks](../Datsci224_2026/Week7/week7.pdf), [convolution and transfer](../Datsci224_2026/Week8/week8.pdf) and [attention](../Datsci224_2026/Week9/week9.pdf) in sequence. Keep 223 self contained. Lecture 06 introduces both filters and embeddings. Lecture 09 can then use both convolution and the token analogy from 07. Moving vision before 06 would require teaching the training loop twice.

**10 and 11.** A randomized comparison asks whether an intervention changed an outcome. Elena’s charts show where to investigate. Follow one late enrollment through a reporting cutoff in 10, then use the same distinction between a missing observation and a recorded zero in 11. The clinic question stands on its own.

## Comics that can do some teaching

The [xkcd index](https://xkcd.com/json.html) through 3343 and comparisons of the artwork turned up these options. None matched the active lecture or BONUS images in either course. Use a replacement where a repeated comic currently takes space. A short joke already works in several places, especially the weather story in 06.

| Lecture | Candidate | Question it sets up |
| --- | --- | --- |
| 01 | [Hard Reboot](https://xkcd.com/1495/) | What evidence disappears when you restart a failing program? |
| 02 | [Leap Seconds](https://xkcd.com/3343/) | How could every timestamp parse correctly while an entire time window is missing? |
| 03 | [Planet Database](https://xkcd.com/3311/) | Which extra condition would exclude Earth from the result? |
| 04 | [Language Nerd](https://xkcd.com/1443/) | Can a word’s spelling alone tell us its part of speech? |
| 05 | [Machine Learning Captcha](https://xkcd.com/2228/) | Would two people label these images the same way? |
| 07 | [Researcher Translation](https://xkcd.com/678/) | Which column quotes the source and which invents an interpretation? |
| 09 | [Satellite Imagery](https://xkcd.com/3173/) | What evidence would distinguish an object in the scene from image processing? |
| 11 | [Error Bars](https://xkcd.com/2110/) | Which uncertainty does the Wilson interval actually describe? |
