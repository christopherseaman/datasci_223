# DataSci 223 lecture review

Keep the current teaching order. The strongest changes would let students see an answer change when they alter a join, a threshold, a model input or a study design. Most of the examples needed to do that are already here.

The recommendations refer to the [lecture sources at dc54a61](https://github.com/christopherseaman/datasci_223/tree/dc54a61). Each lecture page pairs the content review with suggested passages, figures and links from the course collection. Comic previews show a line from the current lecture, the proposed strip and a question that returns to the example.

[Lecture index](#where-to-start) · [Priorities](#which-changes-matter-most) · [Course sequence](#what-students-can-carry-forward) · [Materials](#materials) · [Comics](#comic-candidates)

## Where to start

| Lecture | Keep | First proposed change | Prose words | Fenced lines |
| --- | --- | --- | ---: | ---: |
| <span id="lecture-01"></span>[01 · Debugging](01.md)<br>[Materials](01.md#materials) · [Comics](01.md#comic-previews) | YAML, tests and debugger screenshots | Trace a height in centimetres into a function expecting metres. Catch the silent error with a regression test. | 1,102 | 241 |
| <span id="lecture-02"></span>[02 · Polars](02.md)<br>[Materials](02.md#materials) · [Comics](02.md#comic-previews) | The laptop memory problem | Show how a join turns two readings and three visits into six rows before discussing speed. | 1,775 | 315 |
| <span id="lecture-03"></span>[03 · SQL](03.md)<br>[Materials](03.md#materials) · [Comics](03.md#comic-previews) | The reference cards and Python connection | Compare a membership test and a join when one patient has two qualifying labs. | 1,195 | 249 |
| <span id="lecture-04"></span>[04 · Text analysis](04.md)<br>[Materials](04.md#materials) · [Comics](04.md#comic-previews) | The clinical notes and term heatmap | Show how removing a rare word makes a denial the best match for “chest pain.” | 1,734 | 308 |
| <span id="lecture-05"></span>[05 · Classification](05.md)<br>[Materials](05.md#materials) · [Comics](05.md#comic-previews) | The four ROC scores and model survey | Move a threshold and count reviews, missed cases and false alarms before introducing formulas. | 2,853 | 207 |
| <span id="lecture-06"></span>[06 · Neural networks](06.md)<br>[Materials](06.md#materials) · [Comics](06.md#comic-previews) | The weather parable, curves and misclassified digits | Trace one batch in PyTorch. Mention TensorFlow and Keras briefly. | 2,754 | 177 |
| <span id="lecture-07"></span>[07 · Transformers](07.md)<br>[Materials](07.md#materials) · [Comics](07.md#comic-previews) | Attention, search and prompting | Correct the attention weights. Compare retrieval methods on the same notes. | 2,176 | 107 |
| <span id="lecture-08"></span>[08 · LLM applications](08.md)<br>[Materials](08.md#materials) · [Comics](08.md#comic-previews) | Literature search and the agent loop | Give a fixed workflow and an agent two searches each. Compare eligible studies and trace missing evidence. | 2,180 | 191 |
| <span id="lecture-09"></span>[09 · Vision](09.md)<br>[Materials](09.md#materials) · [Comics](09.md#comic-previews) | Transfer learning, boxes and masks | Group images by patient before splitting. Separate training augmentation from evaluation. | 3,081 | 224 |
| <span id="lecture-10"></span>[10 · Experiments](10.md)<br>[Materials](10.md#materials) · [Comics](10.md#comic-previews) | The guest lecture and launch decision | Restore the confounding table and upgrade rates from the deck. Choose a test from the design. | 1,982 | 10 |
| <span id="lecture-11"></span>[11 · Visualization](11.md)<br>[Materials](11.md#materials) · [Comics](11.md#comic-previews) | The clinic audit | Show which rankings survive missing data. Settle the choice between two sites above the threshold. | 874 | 13 |

Prose estimates exclude headings, pipe tables, standalone images and fenced blocks. Fenced lines include examples, diagrams and output. The guest slide deck sits outside these counts. SQL has 1,244 source lines including 261 lines of tables. Vision has 828 lines and over twice as much prose. The burden of each section matters more than a uniform length target.

## Which changes matter most

* **Correct results first.** Lecture 02 can assign measurements to the wrong facility. Lecture 04 can erase the word “denies.” Lecture 07 prints attention weights that do not follow from the scores. The reviews give small counterexamples to each.
* **Make comparisons fair.** Hold the cohort query fixed in 03 and change how its rows are used. Score the same review capacity in 05. Give both search methods the same evidence budget in 08. In 09, compare models on the same patients with deterministic preprocessing.
* **Separate a rule from its evidence.** The experiment in 10 requires a consistent definition of an upgrade. The audit in 11 needs a way to choose one site when two cross the line. Neither decision follows from the chart alone.

## What students can carry forward

**01 through 03.** DataSci 217 introduced notebook state, environments, grouping, joins and memory use. Begin each new tool with a familiar question. Which input failed? What does one row represent? Did the result keep everyone who qualified? Put the expected result beside the method call.

**04 through 09.** A search result can mention a symptom that the patient denies. The same example can distinguish a useful feature, a correct label, a relevant document and a supported answer. Lecture 07 explains what the model sees. Lecture 08 explains how the application selects that context, checks a response and decides whether to act. Compare fine tuning when the same kind of error persists across representative cases.

DataSci 224 covers [neural networks](../Datsci224_2026/Week7/week7.pdf), [convolution and transfer](../Datsci224_2026/Week8/week8.pdf) and [attention](../Datsci224_2026/Week9/week9.pdf) in sequence. Keep 223 self contained. Lecture 06 introduces both filters and embeddings. Lecture 09 can then use both convolution and the token analogy from 07. Moving vision before 06 would require teaching the training loop twice.

**10 and 11.** A randomized comparison asks whether an intervention changed an outcome. Elena’s charts show where to investigate. Follow one late enrollment through a reporting cutoff in 10, then use the same distinction between a missing observation and a recorded zero in 11. The clinic question stands on its own.

<span id="readings-and-visuals"></span>

## Materials

Start with one change per lecture. Each link jumps to the suggested example and its source. The full list for each week includes alternatives. Local filenames starting with `Materials/` are relative to the course’s `refs/` directory.

| Lecture | What to borrow | What students would see |
| --- | --- | --- |
| [01 · Debugging](01.md#inspect-the-two-responses) | The weather responses from *A Guide to Debugging Python Code* | The same missing field error has two causes. One city uses a different name. The other omits the value. |
| [02 · Polars](02.md#count-readings-or-values) | The repeated value in DataCooker’s time series slides | Two equal readings one minute apart. Counting unique values loses an observation. |
| [03 · SQL](03.md#keep-everyone-in-the-cohort) | Emily Tang’s claims tables | Two people vanish when a date condition moves from the join to the filter. |
| [04 · Text](04.md#a-symptom-with-no-column) | Sebastian Raschka’s vocabulary example | A fourth note mentions nausea. None of the six columns can record the symptom. |
| [05 · Classification](05.md#a-column-of-noise-can-look-important) | Jean Feng’s Titanic example | A random column looks important until students shuffle it on unseen cases. |
| [06 · Neural networks](06.md#when-two-people-disagree) | The exclusive OR drawing in *Neural Networks & Self Organizing Maps* | Two reviewers disagree on opposite corners of a square. A single straight boundary fails. |
| [07 · Transformers](07.md#attention-goes-to-input-positions) | The dog question from DataSci 224 and Transformer Explainer | Two sets of bars answer different questions about the input and the next word. |
| [08 · LLM applications](08.md#who-decides-what-to-read) | The inbox diagram | Three applications can draft the same reply. Only one chooses what to look up next. |
| [09 · Vision](09.md#a-fair-reading-of-a-surprising-result) | UniBench’s digit comparison | A small trained classifier beats much larger models on one task. Who got labeled examples? |
| [10 · Experiments](10.md#follow-three-records-through-the-experiment) | The measurement flowchart | A duplicate, a mixed exposure and an unfinished observation need three different responses. |
| [11 · Visualization](11.md#let-readers-predict-the-result-of-a-click) | BeerViz’s usability findings | Readers expect “filter” to remove items. Change the label to name the panel it controls. |

## Comic candidates

Keep the **15 shared strips** in DataSci 217. The lecture pages account for all **16 repeated placements** in 223, including *Machine Learning* in both 04 and 06. One good joke can replace several repeats. For 08, 10 and 11 the proposals are additions.

| Lecture | First choice | Alternative |
| --- | --- | --- |
| [01](01.md) | [Hard Reboot](01.md#hard-reboot) · Notebook debugging steps | [Bug](01.md#alternative--bug) · Automated testing |
| [02](02.md) | [Bookshelf Sorting](02.md#bookshelf-sorting) · Ordering and quick checks | [Leap Seconds](02.md#alternative--leap-seconds) · Derive keys and time parts |
| [03](03.md) | [Planet Database](03.md#planet-database) · WHERE operators |  |
| [04](04.md) | [Grammar](04.md#grammar) · N-grams | [Language Nerd](04.md#alternative--language-nerd) · Part-of-speech tagging |
| [05](05.md) | [Machine Learning Captcha](05.md#machine-learning-captcha) · Labeling | [K-Means Clustering](05.md#alternative--k-means-clustering) · Unsupervised models |
| [06](06.md) | [Computers vs Humans](06.md#computers-vs-humans) · Cost functions |  |
| [07](07.md) | [New Study](07.md#new-study) · Explicit structure and grounding | [Researcher Translation](07.md#alternative--researcher-translation) · Few-shot examples |
| [08](08.md) | [New Robot](08.md#new-robot) · Agentic LLMs | [AI-Box Experiment](08.md#alternative--ai-box-experiment) · Human-in-the-loop |
| [09](09.md) | [Satellite Imagery](09.md#satellite-imagery) · Digital image representation |  |
| [10](10.md) | [Clinical Trials](10.md#clinical-trials) · Convince people |  |
| [11](11.md) | [Error Bars](11.md#error-bars) · Wilson intervals |  |

All 17 candidates are distinct. The [xkcd index](https://xkcd.com/json.html) includes titles and captions through [3343](https://xkcd.com/3343/). The comparison covers 73 comic placements in DataSci 217 and 53 in 223, including renamed files. *Planet Database* and *Machine Learning Captcha* already have unused copies in the course media. Comics by [Randall Munroe](https://xkcd.com/license.html).
