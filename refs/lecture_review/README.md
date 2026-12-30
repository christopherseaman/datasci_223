# DataSci 223 lecture review

Keep the current teaching order. The strongest changes would let students see an answer change when they alter a join, a threshold, a model input or a study design. Most of the examples needed to do that are already here.

The recommendations refer to the [lecture sources at dc54a61](https://github.com/christopherseaman/datasci_223/tree/dc54a61). Each entry distinguishes what to preserve from suggested changes. Demos and assignments are outside this review.

[Lecture index](#where-to-start) · [Priorities](#which-changes-matter-most) · [Course sequence](#what-students-can-carry-forward) · [Readings and visuals](#readings-and-visuals) · [Comics](#comic-candidates)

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
| [08 · LLM applications](08.md) | Literature search and the agent loop | Give a fixed workflow and an agent two searches each. Compare eligible studies and trace missing evidence. | 2,180 | 191 |
| [09 · Vision](09.md) | Transfer learning, boxes and masks | Group images by patient before splitting. Separate training augmentation from evaluation. | 3,081 | 224 |
| [10 · Experiments](10.md) | The guest lecture and launch decision | Restore the confounding table and upgrade rates from the deck. Choose a test from the design. | 1,982 | 10 |
| [11 · Visualization](11.md) | The clinic audit | Show which rankings survive missing data. Settle the choice between two sites above the threshold. | 874 | 13 |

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

## Readings and visuals

Use these as section links or borrow the indicated comparison in place of an existing example. The lecture reviews include the worked numbers, slide locations and caveats.

| Section | Source | What to use |
| --- | --- | --- |
| 01 · Debugging checklist | [The Debugging Book](https://www.debuggingbook.org/html/DeltaDebugger.html#Manual-Input-Reduction) | Reduce a failing table to the two column names that collide. |
| 02 · Lazy plans | [Polars query optimizations](https://docs.pola.rs/user-guide/lazy/optimizations/) | Annotate the scan with the columns it reads and the rows the predicate retains. Distinguish those two optimizations. |
| 03 · Unmatched rows | [SQLBolt lesson 7](https://sqlbolt.com/lesson/select_queries_with_outer_joins) | Start with buildings and employees. Ask how the same join keeps people who have no claims. |
| 04 · Phrase features | [Raschka’s visual guide](https://magazine.sebastianraschka.com/p/classifier-history-and-jev) | Exchange the words that report and deny a finding. What disappears when a note becomes counts? |
| 05 · Dataset shift | [DataSci 224, slide 20](../Datsci224_2026/Week4/week4.pdf#page=20) | Borrow the question and use the corrected counts below. The arithmetic on the slide mixes two prevalences. |
| 06 · Training curves | [Toronto’s overfitting lesson](https://www.cs.toronto.edu/~lczhang/360/lec/w05/overfit.html) | Use the tiny training set to ask when perfect training accuracy can coexist with poor validation performance. |
| 07 · Attention | [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) | Follow one token through attention to a distribution over next tokens. Distinguish these two sets of weights. |
| 08 · Context assembly | [Harness Engineering 101](https://github.com/IsuruMaduranga/harness-engineering-101/blob/main/src/12-debugging-the-array.md) | Compare the evidence retrieved with the messages actually delivered to the model. |
| 09 · Convolution | [Sobel edge illustration](https://tonio73.github.io/data-science/cnn/CnnEdgeDetection-Keras-Part1.html) | Use its filter pictures with the existing PyTorch explanation. |
| 10 · Confounding | [Smith and colleagues](https://doi.org/10.1002/sim.9234) | Pair the causal diagram in figure 1 with the overlap plot in figure 2. |
| 11 · Linked views | [Gapminder Tools](https://www.gapminder.org/tools/) | Track one country as the year changes. Compare that interaction with holding weeks fixed and selecting a clinic. |

## Comic candidates

These candidates come from the [xkcd API](https://xkcd.com/json.html) through comic 3343. None matched the active lecture or BONUS images in either course. Favor replacing repeated artwork over adding more slides. An unused copy of Planet Database already lives in the Lecture 02 media folder.

| Lecture | Candidate | Question it sets up |
| --- | --- | --- |
| 01 | [Hard Reboot](https://xkcd.com/1495/) beside the debugging checklist | What evidence disappears when you restart a failing program? |
| 02 | [Leap Seconds](https://xkcd.com/3343/) at timestamp parsing | How could every timestamp parse correctly while an entire time window is missing? |
| 03 | [Planet Database](https://xkcd.com/3311/) at `WHERE` | Which extra condition would exclude Earth from the result? |
| 04 | [Language Nerd](https://xkcd.com/1443/) at part of speech tagging | Can a word’s spelling alone tell us its part of speech? |
| 05 | [Machine Learning Captcha](https://xkcd.com/2228/) at labeling | Would two people label these images the same way? |
| 06 | [Computers vs Humans](https://xkcd.com/1875/) before choosing a loss | What outcome could a learner actually optimize here? |
| 07 | [Researcher Translation](https://xkcd.com/678/) at grounding | Which column quotes the source and which invents an interpretation? |
| 08 | [New Robot](https://xkcd.com/2128/) before choosing tools | What job justified giving the system those capabilities? |
| 09 | [Satellite Imagery](https://xkcd.com/3173/) at image artifacts | What evidence would distinguish an object in the scene from image processing? |
| 10 | [Clinical Trials](https://xkcd.com/2530/) at the rollout discussion | Where does a comparison belong in the decision to launch? |
| 11 | [Error Bars](https://xkcd.com/2110/) at the Wilson plot | Which uncertainty does this interval actually describe? |

Two alternatives fit existing examples. [Bug](https://xkcd.com/376/) gives Lecture 01 a date boundary for a regression test. [AI-Box Experiment](https://xkcd.com/1450/) gives Lecture 08 a reason to distinguish a request from permission to act.
