# DataSci 223 lecture review

Keep the current lecture order and use familiar examples from DataSci 217 to introduce new decisions. In 217, students learn how a classification threshold affects missed cases and false alarms. In 223, which classifier catches more cases if staff can review only two records?

The recommendations refer to the [lecture sources at dc54a61](https://github.com/christopherseaman/datasci_223/tree/dc54a61). Each lecture page pairs the content review with suggested passages, figures and links from the course collection. Comic previews show a line from the current lecture, the proposed strip and a question that returns to the example.

[Lecture index](#where-to-start) · [Colab demos](#colab-demos) · [Python and pandas](#python-and-pandas) · [Discussion questions](#questions-for-discussion) · [Where 223 builds on 217](#where-223-builds-on-217) · [Materials](#materials) · [Comics](#comic-candidates)

## Where to start

| Lecture | Keep | One idea to discuss | Lines | Words |
| --- | --- | --- | ---: | ---: |
| <span id="lecture-01"></span>[01 · Debugging](01.md)<br>[Materials](01.md#materials) · [Comics](01.md#comic-previews) | YAML, tests and debugger screenshots | Trace a height in centimetres into a function expecting metres. Catch the silent error with a regression test. | 845 | 3,696 |
| <span id="lecture-02"></span>[02 · Polars](02.md)<br>[Materials](02.md#materials) · [Comics](02.md#comic-previews) | the laptop memory problem | Show how a join turns two readings and three visits into six rows before discussing speed. | 807 | 3,532 |
| <span id="lecture-03"></span>[03 · SQL](03.md)<br>[Materials](03.md#materials) · [Comics](03.md#comic-previews) | the reference cards and Python connection | Compare a membership test and a join when one patient has two qualifying labs. | 1,244 | 5,354 |
| <span id="lecture-04"></span>[04 · Text analysis](04.md)<br>[Materials](04.md#materials) · [Comics](04.md#comic-previews) | the clinical notes and term heatmap | Show how removing a rare word makes a denial the best match for “chest pain.” | 898 | 4,728 |
| <span id="lecture-05"></span>[05 · Classification](05.md)<br>[Materials](05.md#materials) · [Comics](05.md#comic-previews) | the four ROC scores and model survey | Move a threshold and count reviews, missed cases and false alarms before introducing formulas. | 903 | 5,188 |
| <span id="lecture-06"></span>[06 · Neural networks](06.md)<br>[Materials](06.md#materials) · [Comics](06.md#comic-previews) | the weather parable, curves and misclassified digits | Trace one batch in PyTorch. Mention TensorFlow and Keras briefly. | 752 | 5,519 |
| <span id="lecture-07"></span>[07 · Transformers](07.md)<br>[Materials](07.md#materials) · [Comics](07.md#comic-previews) | Attention, search and prompting | Correct the attention weights. Compare retrieval methods on the same notes. | 607 | 3,724 |
| <span id="lecture-08"></span>[08 · LLM applications](08.md)<br>[Materials](08.md#materials) · [Comics](08.md#comic-previews) | Literature search and the agent loop | Give a fixed workflow and an agent two searches each. Compare eligible studies and trace missing evidence. | 757 | 4,173 |
| <span id="lecture-09"></span>[09 · Vision](09.md)<br>[Materials](09.md#materials) · [Comics](09.md#comic-previews) | Transfer learning, boxes and masks | Group images by patient before splitting. Separate training augmentation from evaluation. | 828 | 5,161 |
| <span id="lecture-10"></span>[10 · Experiments](10.md)<br>[Materials](10.md#materials) · [Comics](10.md#comic-previews) | the guest lecture and launch decision | Restore the confounding table and upgrade rates from the deck. Choose a test from the design. | 404 | 2,262 |
| <span id="lecture-11"></span>[11 · Visualization](11.md)<br>[Materials](11.md#materials) · [Comics](11.md#comic-previews) | the clinic audit | Show which rankings survive missing data. Settle the choice between two sites above the threshold. | 135 | 1,593 |

`wc */lecture_*.md` counts **8,180 lines and 44,930 words** across the 11 Markdown files. That includes headings, table cells, Markdown syntax, image descriptions, code and output. Lecture 10 also has a separate [guest slide deck](../../10/media/ab_testing_lecture.pdf).

SQL and vision differ by only 193 words. SQL devotes 261 lines to tables, many for reference. Which cards should students use as a lookup? Vision puts half the lecture before the first break. Could some of that space go to transfer learning?

## Colab demos

Use [DataSci 217’s direct Colab links](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/04/README.md?plain=1#L196) under each lecture break. [Lecture 11](../../11/lecture_11.md#L48) shows the layout. The course repository can host inputs alongside the notebooks. Cloudflare is also available for larger files, as in classification.

## Python and pandas

Carry forward [DataSci 217’s course environment](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/03/README.md?plain=1#L39). Use **Python 3.13** and **uv** locally, with **pandas 3.0.5** wherever pandas appears. Put a single setup reminder at the top of Assignment 01. The [223 authoring guidance](../../CLAUDE.md#L31) still specifies Python 3.12 and manual environment creation.

For the optional local workflow, supply `.python-version` containing `3.13`, a `pyproject.toml` with direct dependencies and a generated `uv.lock`. [DataSci 217’s pandas project](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/04/demo/pyproject.toml) pins `pandas==3.0.5`. A minimum Python version alone can select a newer interpreter.

| Setting | What students should see |
| --- | --- |
| [Supplied local project](01.md#which-python-ran-the-code) | Create the environment once, activate it and run [`uv sync`](https://docs.astral.sh/uv/concepts/projects/sync/). Choose the project interpreter in VS Code. |
| [New dependency](https://docs.astral.sh/uv/concepts/projects/dependencies/) | Use `uv add` to record the package. Use `uv run` to run a project command. |
| [Colab](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/04/README.md?plain=1#L143) | Keep the notebook’s `%pip` cell. Colab supplies its own interpreter. |
| [Folder with only requirements.txt](02.md#python-and-pandas) | Label this alternative explicitly. Use `uv pip install -r requirements.txt` inside its own environment. |

Six lectures contain 15 direct `pip install` examples. Replace the repeated setup in [01](01.md#which-python-ran-the-code), then distinguish required packages from optional tools in [03](03.md#python-and-pandas), [04](04.md#python-and-pandas), [05](05.md#project-packages), [07](07.md#project-packages) and [08](08.md#project-packages).

[Lecture 02](02.md#python-and-pandas) can compare memory use for two ways of storing the same text. [Lecture 11](11.md#python-and-pandas) can show the difference between a clinic reporting zero visits and one sending no records.

<span id="which-changes-matter-most"></span>

## Questions for discussion

* **Where could a worked example teach the wrong lesson?** The join in [02](02.md) can assign measurements to the wrong facility. Text cleaning in [04](04.md) can erase “denies.” The attention weights in [07](07.md) disagree with the printed scores.
* **What should stay fixed when comparing methods?** Try the same patients in [03](03.md), review capacity in [05](05.md), search limit in [08](08.md) and evaluation images in [09](09.md).
* **Which decisions need an explicit rule?** In [10](10.md), when does the 48 hour window for an upgrade begin? In [11](11.md), which clinic gets the one available audit when two cross the threshold?

<span id="what-students-can-carry-forward"></span>

## Where 223 builds on 217

DataSci 217 is a prerequisite. These examples from its lectures let 223 start with a problem students can already recognize.

| Lecture in 223 | What students saw in 217 | Where to take it in 223 |
| --- | --- | --- |
| [01 · Debugging](01.md) | [05 · Cleaning column names](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/05/README.md?plain=1#L488) fixes a trailing space in `'Patient ID '`. | Add a second column called `patient_id`. The [normalizer](../../01/lecture_01.md#L316) gives both columns the same name. What should a regression test catch? |
| [02 · Polars](02.md) | [08 · Measuring memory](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/08/README.md?plain=1#L489) shrinks a clinic column from 30.4 MB to 2 MB. | What if the file is too large to load first? Read the Polars query plan to see which columns the scan can skip. |
| [03 · SQL](03.md) | [06 · Merge checks](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/06/README.md?plain=1#L282) predict which keys will repeat. [09 · Grouped shifts](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/09/README.md?plain=1#L718) keep each patient’s history separate. | Use `EXISTS` to select eligible patients. Use `LAG` with a patient partition and time order to keep every visit beside its predecessor. |
| [04 · Text analysis](04.md) | [05 · String matching](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/05/README.md?plain=1#L550) finds a phrase with `.str.contains()`. | “Reports chest pain” and “denies chest pain” both match. Which features preserve the distinction for a classifier? |
| [05 · Classification](05.md) | [10 · Choosing a threshold](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/10/README.md?plain=1#L502) weighs missed cases against false alarms on validation data. | Two cutoffs give 75% accuracy. One flags a single case and the other flags three. Which fits the available staff? |
| [06 · Neural networks](06.md) | [10 · The Keras classifier](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/10/README.md?plain=1#L637) introduces epochs, an optimizer and validation loss. | Use the familiar `fit()` call to introduce a PyTorch training loop. Which step changes a weight? What stays fixed during validation? |
| [10 · Experiments](10.md) | [08 · Simpson’s paradox](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/08/README.md?plain=1#L232) shows higher recovery within both severity groups and lower recovery overall. | Connect that reversal to the guest lecture’s aspirin table. How does random assignment change who gets treated? |
| [11 · Visualization](11.md) | [08 · Linked highlighting](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/08/README.md?plain=1#L127) keeps selected points visible across plots. [11 · Interpreting a gap](https://github.com/christopherseaman/datasci_217/blob/a1c822c941ddf9f7251f6d71055b8ef3486973e8/11/README.md?plain=1#L148) contrasts zero pickups with a missing sensor reading. | Highlight one clinic in the overview and filter only the detail. Show a gap when no appointments have complete follow up. |

[Lecture 11’s introduction](../../11/lecture_11.md#L5) credits 10 with explaining incomplete follow up. The guest lecture leaves that point implicit. Use [one late enrollment](10.md#read-the-actual-experiment) to show why 12 hours of observation cannot establish zero upgrades in 48 hours.

### Why keep lectures 07 through 09 in this order?

[07](07.md) can reuse the denial from 04 and the embeddings from 06. A search retrieves a relevant note. Does the note support the claim that the patient has chest pain?

[08](08.md) can then ask where a wrong answer came from. If retrieval omitted the note, change the search. If the model ignored “denies,” test examples in the prompt before considering fine tuning. If an agent skipped the search, check how the harness verifies that evidence was collected.

DataSci 224 places [convolution and transfer](../Datsci224_2026/Week8/week8.pdf) between [neural networks](../Datsci224_2026/Week7/week7.pdf) and [attention](../Datsci224_2026/Week9/week9.pdf). Students may take 224 concurrently in a future year. Keeping [vision in 09](09.md) lets 223 teach convolution in 06 and attention in 07 first. Students can then compare a filter moving across pixels with attention across image patches.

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

All 17 candidates are distinct. The [xkcd index](https://xkcd.com/json.html) includes titles and captions through [3343](https://xkcd.com/3343/). The comparison covers 73 comic placements in DataSci 217 and 53 in 223, including renamed files. *Planet Database* and *Machine Learning Captcha* already have unused copies in the course media.

Randall Munroe publishes the xkcd comics shown in these reviews under [CC BY-NC 2.5](https://xkcd.com/license.html).
