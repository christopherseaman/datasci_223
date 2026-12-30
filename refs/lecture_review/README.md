# DataSci 223 lecture review

Keep the current teaching order. The strongest changes would let students see an answer change when they alter a join, a threshold, a model input or a study design. Most of the examples needed to do that are already here.

The recommendations refer to the [lecture sources at dc54a61](https://github.com/christopherseaman/datasci_223/tree/dc54a61). Each entry distinguishes what to preserve from suggested changes. Demos and assignments are outside this review.

[Lecture index](#where-to-start) · [Priorities](#which-changes-matter-most) · [Course sequence](#what-students-can-carry-forward) · [Readings and visuals](#readings-and-visuals) · [Comics](#comic-candidates)

## Where to start

| Lecture | Keep | First proposed change | Prose words | Fenced lines |
| --- | --- | --- | ---: | ---: |
| [01 · Debugging](#lecture-01) | YAML, tests and debugger screenshots | Trace a height in centimetres into a function expecting metres. Catch the silent error with a regression test. | 1,102 | 241 |
| [02 · Polars](#lecture-02) | The laptop memory problem | Show how a join turns two readings and three visits into six rows before discussing speed. | 1,775 | 315 |
| [03 · SQL](#lecture-03) | The reference cards and Python connection | Compare a membership test and a join when one patient has two qualifying labs. | 1,195 | 249 |
| [04 · Text analysis](#lecture-04) | The clinical notes and term heatmap | Show how removing a rare word makes a denial the best match for “chest pain.” | 1,734 | 308 |
| [05 · Classification](#lecture-05) | The four ROC scores and model survey | Move a threshold and count reviews, missed cases and false alarms before introducing formulas. | 2,853 | 207 |
| [06 · Neural networks](#lecture-06) | The weather parable, curves and misclassified digits | Trace one batch in PyTorch. Mention TensorFlow and Keras briefly. | 2,754 | 177 |
| [07 · Transformers](#lecture-07) | Attention, search and prompting | Correct the attention weights. Compare retrieval methods on the same notes. | 2,176 | 107 |
| [08 · LLM applications](#lecture-08) | Literature search and the agent loop | Give a fixed workflow and an agent two searches each. Compare eligible studies and trace missing evidence. | 2,180 | 191 |
| [09 · Vision](#lecture-09) | Transfer learning, boxes and masks | Group images by patient before splitting. Separate training augmentation from evaluation. | 3,081 | 224 |
| [10 · Experiments](#lecture-10) | The guest lecture and launch decision | Restore the confounding table and upgrade rates from the deck. Choose a test from the design. | 1,982 | 10 |
| [11 · Visualization](#lecture-11) | The clinic audit | Show which rankings survive missing data. Settle the choice between two sites above the threshold. | 874 | 13 |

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

The two courses share **15 comics across 16 placements in 223**. The plan below keeps each shared comic in 217. It assigns each suggested addition only once. The numbered links open Randall Munroe’s [xkcd](https://xkcd.com/). The [API](https://xkcd.com/json.html) supplies titles and captions through 3343. Artwork checks covered 73 labeled placements in 217 and 53 in 223, including renamed images and the two versions of Combination Vision Test.

### New choices by lecture

Use the saved copies of Planet Database in 02 and Machine Learning Captcha in 09. Neither appears in the current lectures. One relevant joke can replace several repeated comics.

| Lecture | Candidate | Question it sets up |
| --- | --- | --- |
| 01 | [Hard Reboot](https://xkcd.com/1495/) beside the debugging checklist | What evidence disappears when you restart a failing program? |
| 02 | [Bookshelf Sorting](https://xkcd.com/2791/) at ordering | What gets lost when pages from different books are sorted together? Apply that question to readings from different patients. |
| 03 | [Planet Database](https://xkcd.com/3311/) at `WHERE` | Which extra condition would exclude Earth from the result? |
| 04 | [Grammar](https://xkcd.com/3229/) before bigrams | Can you reconstruct word order from a count table? |
| 05 | [Machine Learning Captcha](https://xkcd.com/2228/) at labeling | Would two people label these images the same way? |
| 06 | [Computers vs Humans](https://xkcd.com/1875/) before choosing a loss | What outcome could a learner actually optimize here? |
| 07 | [New Study](https://xkcd.com/1295/) beside grounding | Does repeating a statistic accurately tell us where the number came from? |
| 08 | [New Robot](https://xkcd.com/2128/) before choosing tools | What job justified giving the system those capabilities? |
| 09 | [Satellite Imagery](https://xkcd.com/3173/) at image artifacts | What evidence would distinguish an object in the scene from image processing? |
| 10 | [Clinical Trials](https://xkcd.com/2530/) at the rollout discussion | Where does a comparison belong in the decision to launch? |
| 11 | [Error Bars](https://xkcd.com/2110/) at the Wilson plot | Which uncertainty does this interval actually describe? |

### Resolve every repeat

The locations identify the original lecture lines. The table treats each placement as a choice about the surrounding material. The named replacements are the same proposals as above.

| 223 lecture and line | Already in 217 | Action for 223 |
| --- | --- | --- |
| [01 line 28](../../01/lecture_01.md#L28) | 02 line 87 · Git 1597 | Keep the puppy. Place Hard Reboot before the debugging checklist. |
| [02 line 42](../../02/lecture_02.md#L42) | 07 line 511 · Data Quality 2739 | Open with the 16 GB comparison. |
| [02 line 431](../../02/lecture_02.md#L431) | 05 line 62 · Flawed Data 2494 | Pair the query plan with the six joined rows. This file lacks an xkcd prefix. |
| [02 line 598](../../02/lecture_02.md#L598) | 05 line 915 · Data Pipeline 2054 | Place Bookshelf Sorting by the ordering card. |
| [02 line 649](../../02/lecture_02.md#L649) | 08 line 474 · Workflow 1172 | Keep the memory curve and the existing Datacenter Scale joke. |
| [03 line 581](../../03/lecture_03.md#L581) | 04 line 440 · Selection Bias 2618 | Move the humor to `WHERE` with Planet Database. |
| [04 line 674](../../04/lecture_04.md#L674) | 08 line 518 · Automation 1319 | Use Grammar to motivate phrase features. |
| [04 line 840](../../04/lecture_04.md#L840) | 03 line 35 · Python Environment 1987 | Show which name disappears after normalization. |
| [04 line 898](../../04/lecture_04.md#L898) | 10 line 22 · Machine Learning 1838 | End with the search result that retrieves a denial. |
| [05 line 477](../../05/lecture_05.md#L477) | 10 line 579 · Ensemble Model 1885 | Let the tree probability example close this section. |
| [05 line 627](../../05/lecture_05.md#L627) | 09 line 22 · Curve Fitting 2048 | Use Machine Learning Captcha at labeling and keep the overfitting drawing. |
| [05 line 657](../../05/lecture_05.md#L657) | 09 line 475 · Extrapolating 605 | The spinner pictures already carry the joke. |
| [06 line 159](../../06/lecture_06.md#L159) | 10 line 22 · Machine Learning 1838 | Use Computers vs Humans to introduce the objective. This comic also repeats in 223 Lecture 04. |
| [06 line 532](../../06/lecture_06.md#L532) | 10 line 679 · Trained a Neural Net 2173 | Use the misclassified eights to ask which errors each model fixed. |
| [07 line 605](../../07/lecture_07.md#L605) | 04 line 890 · Standards 927 | Use New Study at the evidence check. |
| [09 line 791](../../09/lecture_09.md#L791) | 07 line 827 · Heatmap 1138 | Use Satellite Imagery beside the image artifact discussion. |

### Alternatives for a different emphasis

Choose [Bug](https://xkcd.com/376/) for a date boundary in 01 or [Leap Seconds](https://xkcd.com/3343/) for gaps in 02. [Language Nerd](https://xkcd.com/1443/) fits part of speech tagging in 04. [K-Means Clustering](https://xkcd.com/2731/) asks who picked the number of groups in 05. [Researcher Translation](https://xkcd.com/678/) separates quotation from interpretation in 07. [AI-Box Experiment](https://xkcd.com/1450/) separates requests from permission to act in 08.

<section id="lecture-01">

## 01 · Defensive programming and debugging

Keep the three blocks and let one reproducible failure connect them.

### Coverage and order

| Current sequence | What earns its place | Suggested adjustment |
| --- | --- | --- |
| [Working environment](../../01/lecture_01.md#L26), notebooks, YAML, Git | A fresh kernel and explicit settings make a bug reproducible. | Keep interpreter, directory, kernel and YAML together. Treat Git and shell commands as quick lookup. |
| [Defensive programming](../../01/lecture_01.md#L269), testing, exceptions and logging | The missing column check gives students a specific promise to test. | Put the actionable error table beside that check. Introduce exceptions before testing an expected exception. |
| [Debugging](../../01/lecture_01.md#L609), breakpoints, notebook inspection and regression tests | The screenshots show where to look when a value changes. | Move the checklist at line 781 before the debugger controls. Keep the closing duck. |

DataSci 217 already teaches environments, notebook state and data contracts. The new skill is finding the first violated assumption and making the failure repeatable. Keep YAML here because Lecture 02 uses it to describe a pipeline.

### Highest priority

The [file reader](../../01/lecture_01.md#L521) turns a missing file into an empty list. The [later loader](../../01/lecture_01.md#L571) raises an error for the same situation. Make the distinction explicit. A missing required roster should stop the analysis. An optional lookup can have a documented fallback. A valid file with zero records is a third outcome.

The [guard clause](../../01/lecture_01.md#L596) checks for `patient_id` before accessing an unchecked `age`. A table with only `patient_id` produces `KeyError`. Reuse the schema check for both fields. Show the resulting message beside the failing row of code.

The [normalizer](../../01/lecture_01.md#L316) creates a second failure. Two input columns named `Patient ID ` and `patient_id` become `patient_id`. The [schema check](../../01/lecture_01.md#L290) passes, yet selecting that name returns a table instead of a Series. Check [label uniqueness](https://pandas.pydata.org/docs/user_guide/duplicates.html) immediately after cleaning. Show both original names in the error. This gives the pure function and its caller different responsibilities.

### Length and emphasis

There are 29 fenced examples in 845 lines. Keep the reference cards. The [SSL formatting comparison](../../01/lecture_01.md#L392) spends almost 40 lines on unfamiliar machinery. One lint message already makes the point.

The [deliberately flaky test](../../01/lecture_01.md#L453) is a good joke if followed by a useful test. The strongest example already exists across three sections. The [YAML bounds](../../01/lecture_01.md#L147) accept a height of 175 cm. The [BMI function](../../01/lecture_01.md#L629) expects metres. Both calls below finish successfully.

| Source row | Height passed to the function | Calculated BMI |
| --- | ---: | ---: |
| 70 kg, 175 cm | 175 | 0.00229 |
| 70 kg, 175 cm | 1.75 | 22.9 |

The [existing helper test](../../01/BONUS.md#L116) passes even if the caller forgets the conversion. Watch both height values at the call site. A breakpoint above 50 misses this error. A regression test starting with the original row checks the conversion and the calculation together. Keep the column test too. It illustrates an exception, while this one catches a plausible programming mistake that raises none.

### Which tool answers the question?

DataSci 217 uses `uv` with `pyproject.toml` first. [Lecture 01](../../01/lecture_01.md#L84) opens with `venv` and `requirements.txt`. A brief note on which files students have explains the switch. Keep the environment refresher and reclaim space from duplicate Git, magics and launch settings in BONUS.

| Observation | First check | Evidence |
| --- | --- | --- |
| Only the notebook fails | Compare `sys.executable` and working directory, then restart the kernel. | The paths expose different environments or inputs. A clean run exposes hidden state. |
| Every file fails on the same column | Check the schema before processing. | The error names the missing field and file. |
| One valid row gives an absurd result | Pause at the first transformation that changes units. | Watch shows the value the function actually received. |
| Yesterday’s fix fails again | Run the smallest saved example with pytest. | A fixed input and expected output reproduce the regression. |

These choices give the debugger screenshots a purpose. Keep the small print example as the first inspection tool. For contrast, omitting the square gives 51.4 instead of 29.4 for 90 kg and 1.75 m. The [pictured breakpoint](../../01/lecture_01.md#L675) does catch that error. Both printed functions already square the height correctly, so label this as a proposed fault.

Replace the [second helper](../../01/lecture_01.md#L822) with two tests of the same reader. A missing column and a collision should fail with different messages. Borrow [manual input reduction from The Debugging Book](https://www.debuggingbook.org/html/DeltaDebugger.html#Manual-Input-Reduction). Remove columns while preserving the failure. For this collision the two headers suffice. Use [Debug Test in VS Code](https://code.visualstudio.com/docs/python/testing#_debug-tests) on the saved test to inspect the offending names. Keep the “clinically tested” joke beside the empty passing test.

### Technical updates

* The [warmup](../../01/lecture_01.md#L45) can commit unrelated changes to tracked files. Substitute `git status --short` and `git diff`. Save committing for a deliberate selection of files.
* Continuing past [the exception breakpoint](../../01/lecture_01.md#L683) silently consumes the failure. Put `raise` after `breakpoint()` so the caller still receives the original exception.
* [Test outcomes](../../01/lecture_01.md#L450) imply an infinite loop automatically fails. Distinguish a [traceback dump](https://docs.pytest.org/en/stable/how-to/failures.html) from an enforced timeout. Show [`pytest.raises`](https://docs.pytest.org/en/stable/how-to/assert.html) around the actual schema check.
* [File reading](../../01/lecture_01.md#L490) promises dictionaries but returns strings. The same mismatch recurs at lines 521 and 571. Use `list[str]` for a line reader and count rows separately from unique patients.

* [Setup](../../01/lecture_01.md#L77) mixes Windows and WSL. WSL Bash uses [POSIX activation](https://docs.python.org/3.12/library/venv.html). A virtual environment isolates packages. Refer sensitive data decisions to [UCSF storage guidance](https://secureresearch.ucsf.edu/ucsf-data-storage-research).
* [Configuration](../../01/lecture_01.md#L350) reads the same CSV path as Parquet. Use the separate Parquet key. The [logging example](../../01/lecture_01.md#L566) needs one [logging configuration](https://docs.python.org/3.12/library/logging.html#logging.basicConfig) because the second call normally has no effect.
* [Launch settings](../../01/lecture_01.md#L743) include server arguments for a BMI script. Remove those arguments and use [`debugpy`](https://code.visualstudio.com/docs/python/debugging).
* [Git](../../01/lecture_01.md#L28) repeats comic 1597 from DataSci 217. The puppy and notebook jokes already cover this block.

[Open lecture 01](../../01/lecture_01.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-02">

## 02 · Scaling tabular workflows with Polars

Keep the laptop memory problem and show how to preserve the answer as the data grow.

### Coverage and order

The [16 GB comparison](../../02/lecture_02.md#L17) gives students a reason to learn another library. The [pandas translation table](../../02/lecture_02.md#L105) builds directly on DataSci 217’s joins, group counts and memory measurements. The [distinct patient and prefix examples](../../02/lecture_02.md#L244) deserve their place. A second diagnosis can change a count of events without changing a count of people.

| Current block | Suggested emphasis |
| --- | --- |
| Memory, columnar layout, expressions, joins and conversion | End with a small site report. Name the unit of each row before filtering. |
| Lazy execution, streaming, sinks and limits | Move the join here. Compare the expected row count with the query result before inspecting speed. |
| Configuration, monitoring and command line options | Use the same report to choose an output strategy and confirm the totals. |

### Highest priority

The [grain table](../../02/lecture_02.md#L277) correctly identifies repeated records on both sides. The [monthly report](../../02/lecture_02.md#L312) and [configured query](../../02/lecture_02.md#L743) then join on patient alone. This is a useful counterexample if students see the consequence.

| One patient at one facility | Rows | Distinct patients |
| --- | ---: | ---: |
| Vital readings | 2 | 1 |
| Visits | 3 | 1 |
| Every reading matched to every visit | 6 | 1 |

The configured report labels six joined rows as six patients. Even a single match can be wrong. The [monthly filter](../../02/lecture_02.md#L312) selects facilities from encounters. A patient seen at A can bring in a reading taken at B. Filter the measurement facility directly for this report. If the question requires visit attribution, require a reliable visit key first. This sets up the SQL join checks in Lecture 03.

Correcting the count alone leaves a subtler problem. Patient X has readings of 70 and 80 and two visits. Patient Y has one reading of 120 and one visit. The three readings average 90. The joined values average 84 because X contributes four rows. Distinct patient counts still give two. Check both the count and the mean before calling a faster implementation equivalent.

### Two useful decisions to keep

* The [HbA1c example](../../02/lecture_02.md#L575) works even better with a correct join. One patient contributes 6, 6 and 6. A second contributes 10. The mean reading is 7. The mean of the two patient averages is 8. Both answer real questions. Giving patients equal weight requires grouping within patient first. That also reduces the number of rows to join.
* The [overnight filter](../../02/lecture_02.md#L225) invites a useful question from DataSci 217’s time series unit. Which diary date owns readings at 23:55 and 00:05? If the diary uses wake date, both belong to the second date. Extracting calendar dates splits the night.

### Where the translation breaks

With IDs `[7, 7, null]` and readings `[70, 80, 120]`, the [distinct count card](../../02/lecture_02.md#L257) counts two values. Use `pl.col("patient_id").drop_nulls().n_unique()` inside the aggregation to count one identifiable patient, as SQL would. If all measurements qualify, keep all three for the reading mean of 90. Filtering entire rows changes that mean to 75. Report one reading with no ID.

Introduce the difference between building and executing a plan before the [first streaming collection](../../02/lecture_02.md#L351). Pair the [plan](../../02/lecture_02.md#L417) directly with the HbA1c query. Use a Parquet row group with a date range outside the filter to illustrate skipped reads. A filter on CSV can discard rows early while still reading the file.

### When a summary fits and the readings do not

The [streaming snippet](../../02/lecture_02.md#L456) executes twice and checks the first output. The [sample](../../02/lecture_02.md#L540) collects everything before taking 2,000 rows. Replace the two snippets with a choice based on the requested result.

| Requested result | Execution | Check |
| --- | --- | --- |
| Monthly totals for two sites in one calendar year | Collect the grouped report, at most 24 rows. | Identify missing site months and sum the reading counts. |
| Every qualifying reading | Write directly with `sink_parquet`. | Scan the saved file. Compare its row count with the grouped total. Use `head(2000)` before collection for a preview. |

The preview bounds the returned rows. A global sort earlier in the query can still require the whole input. Replace the [automatic second export](../../02/lecture_02.md#L635) with a CSV of the small summary when needed.

Slides 31 and 32 of the DataCooker time series deck ask which details can survive a compact representation. Adapt that question to two nights with readings `[70, 70]` and `[50, 90]`. Both average 70. A question about peaks needs more than the mean. The [DuckDB comparison of filter placement](https://duckdb.org/2021/05/14/sql-on-pandas.html#joins) gives an optional bridge to SQL.

### Technical updates

* The [translation card](../../02/lecture_02.md#L112) overwrites `weight` with BMI in Polars 2.2.0. Add `.alias("bmi")` and specify height in metres. Use `.select(...)` after lazy scans and [`schema_overrides`](https://docs.polars.io/api/python/stable/reference/api/polars.scan_csv.html) for selected CSV types. Standardize collection on `engine="streaming"`.

* [CSV dates](../../02/lecture_02.md#L236) can arrive already parsed. Polars 2.2.0 rejected `.str.strptime` on inferred datetimes and the [opposite comparison](../../02/lecture_02.md#L347) between text and a datetime. Parse once and inspect the schema. For the [configured cutoff](../../02/lecture_02.md#L742), use Python’s `datetime.fromisoformat` rather than calling it on [`pl.datetime`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.datetime.html).
* The [120 GB row](../../02/lecture_02.md#L33) promises too much. A [streaming query](https://docs.pola.rs/user-guide/concepts/streaming/) can still require significant memory. A collected result must fit. Replace the [eager conversion](../../02/lecture_02.md#L372) with a scan and a Parquet sink when the original file exceeds memory.

* [SQLContext](../../02/lecture_02.md#L496) now supports [common table expressions](https://docs.polars.io/user-guide/sql/cte/). The example also escapes its triple quotes outside a string. Keep the working alternative in BONUS until students learn SQL.

### Length and visuals

Place the [profiling comparison](../../02/BONUS.md#L26) beside the [benchmark](../../02/lecture_02.md#L171). Label peak process memory separately from the size of the result. A small result can hide a large working set. The [batch command](../../02/lecture_02.md#L767) takes `--config` but the parser below only accepts input, output and engine. One consistent interface is enough.

The first block spans 388 lines. The 315 fenced lines across the lecture warrant more attention than the prose length. Show only configuration fields the query actually reads. Keep the SQL alternative and detailed profiling in [BONUS](../../02/BONUS.md). Pair the query plan with the six row example. DataSci 217 already uses comics 2739, 2494, 2054 and 1172 at lines 42, 431, 598 and 649 here. The remaining health data and datacenter jokes can stay.

[Open lecture 02](../../02/lecture_02.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-03">

## 03 · SQL

Keep the breadth of the SQL reference and organize the main explanation around the shape of each result.

### Coverage and order

| Existing material | Recommended sequence |
| --- | --- |
| [Notebooks and connections](../../03/lecture_03.md#L60), selection, missing values, counts | Keep the opening question. Show one table, one connection and one result before comparing engines. |
| [Imports](../../03/lecture_03.md#L382), grouping, joins, execution order | Bring the execution diagram forward to explain why `WHERE` and `HAVING` differ. Put `COUNT(DISTINCT ...)` beside the other counts. |
| [Subqueries](../../03/lecture_03.md#L738), named queries, windows, writes, dates, views, performance and pandas | Teach `EXISTS` here with its first subquery. End with a window calculation and the reduced table in pandas. |

DataSci 217 teaches merge cardinality, and Lecture 02 shows why counting people differs from counting events. The [join checks](../../03/lecture_03.md#L587) turn that experience into a reusable habit. Keep the [SQL and Python section](../../03/lecture_03.md#L1043). It answers the practical question of where to stop querying and start plotting.

### Turn a discrepancy into the central example

One patient has two qualifying A1C results, 8 and 9. The current queries produce different answers in SQLite.

| Query | Rows returned | Question answered |
| --- | ---: | --- |
| [Membership test](../../03/lecture_03.md#L756) | 1 | Who ever qualified? |
| [Join to the named query](../../03/lecture_03.md#L792) | 2 | How many matching results were there? |
| Join after selecting distinct patient IDs | 1 | Who belongs in the cohort? |

Keep `high_a1c` and the selected columns identical in both queries. Change only the use of its rows, from `IN (SELECT patient_id FROM high_a1c)` to `JOIN high_a1c`. Otherwise the simultaneous introduction of a named query can make students blame the CTE for the extra row.

Show these results beside the join illustration. Check that demographics contains one row per patient. The [missing value table](../../03/lecture_03.md#L195) is excellent. Apply it to the [age expression](../../03/lecture_03.md#L292) so an unknown age does not become “minor.” Preserve a numeric lab column for analysis. For display, `COALESCE(CAST(value AS VARCHAR), 'missing')` handles missing numbers in both engines. DuckDB can reject mixing numbers and text without the cast.

### Count what survived a join

The [left join](../../03/lecture_03.md#L623) illustrates which side survives. Reverse the question to find patients without a recorded A1C value. Start with one demographics row per patient. Put the test name condition in `ON`. Moving it to `WHERE` discards the first patient below.

| History | `COUNT(*)` | `COUNT(l.patient_id)` | `COUNT(l.value)` |
| --- | ---: | ---: | ---: |
| Another test only | 1 | 0 | 0 |
| A1C recorded without a value | 1 | 1 | 0 |
| Two measured A1C values | 2 | 2 | 2 |

This small SQLite result explains something the join diagram cannot. One output row can represent no matching tests. For a shorter alternative, reuse the [membership example](../../03/lecture_03.md#L338) with roster IDs 1 and 2 and lab IDs 1 and NULL. `NOT IN` returns nobody. A correlated `NOT EXISTS` correctly returns patient 2. The missing identifier makes the first comparison unknown. Choose one of these illustrations in class.

As an alternative to another join diagram, adapt slides 11 and 12 from Emily Tang’s *Using SQL for large scale healthcare claims data*. The accompanying synthetic files contain 13 cohort members and 20 claims. Matching on ID produces 15 claims. Eleven fall between each person’s index and end dates. Put the date conditions in `ON` to retain all 13 people. IDs 10 and 20 each have a claim after follow up. Moving the conditions to `WHERE` drops both people.

### Breadth worth keeping

Keep both [DuckDB date examples](../../03/lecture_03.md#L936) together. Two visits in January of different years produce one seasonal total with `date_part` and two monthly totals with `date_trunc`. A single before and after table teaches why the distinction matters. Reuse the [2024 cutoff](../../03/lecture_03.md#L1061) in the connector examples below it. Switching to pandas should preserve the report population.

The site displays seven Mermaid blocks as highlighted source. Replace the [grouping diagram](../../03/lecture_03.md#L530) with the existing department table in descending order of average cost. The reference condition `HAVING COUNT(*) > 3` keeps all three groups. Try `HAVING COUNT(*) >= 6`. Oncology has the highest average cost but only five visits. It disappears. The other means stay unchanged. Preserve the [execution diagram](../../03/lecture_03.md#L702) as an image beside the complete query.

DataSci 217’s grouped `shift` makes [`LAG`](../../03/lecture_03.md#L818) a natural second window example. Show the previous cost next to each current visit without losing the visit rows. Keep the Complexity Analysis joke with performance. Proxy Variable would fit beside the A1C cohort definition.

### Accuracy and pacing

* The [connection card](../../03/lecture_03.md#L89) uses `clinic.db` for both engines. Use separate files named `clinic.sqlite` and `clinic.duckdb`. Their native file formats differ.
* For the [pattern example](../../03/lecture_03.md#L363), `'a1c' LIKE '%A1C%'` succeeds in default SQLite and fails in DuckDB. Normalize case for these ASCII codes or label the engine.
* The [cohort insert](../../03/lecture_03.md#L1222) targets the [view](../../03/lecture_03.md#L997). Use a separate destination table with explicit columns.
* [Notebook setup](../../03/lecture_03.md#L135) needs a cell boundary before `%%sql`. In JupySQL 0.11.1 the captured result requires `.DataFrame()` with default settings.
* The [date examples](../../03/lecture_03.md#L917) need engine labels. Casting the text `2026-10-31` to DATE yielded 2026 in SQLite. Use [SQLite date functions](https://www.sqlite.org/lang_datefunc.html) or teach these examples in DuckDB.
* [Table creation](../../03/lecture_03.md#L465) combines explicit columns with `AS COPY`. SQLite and DuckDB reject this syntax. Keep the existing `CREATE TABLE AS SELECT` example. Use separate creation and import statements for explicit types.
* The [running total](../../03/lecture_03.md#L824) needs a tie rule. Same day costs of 220 and 125 give 345 twice in both engines. Order by date and encounter ID with a [row frame](https://www.sqlite.org/windowfunctions.html) for a running total per visit.
* Label [materialized views](../../03/lecture_03.md#L1005) as a [PostgreSQL example](https://www.postgresql.org/docs/current/sql-creatematerializedview.html). In [safe division](../../03/lecture_03.md#L1166), `3 / NULLIF(4,0)` returns 0 in [SQLite](https://www.sqlite.org/lang_expr.html) and 0.75 in DuckDB. Start with `1.0 * numerator`.

The 1,244 lines include 261 table rows and only about 1,195 prose words. Keep the cards. Group writes, administrative details and the optional appendix with [BONUS](../../03/BONUS.md), which already holds much of that material. Keep an ordinary date grouping and a view in class. The repeated Selection Bias comic at line 581 could yield its space to the two lab results.

[Open lecture 03](../../03/lecture_03.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-04">

## 04 · Natural language processing

Keep the clinical notes and use their disagreements to distinguish finding a phrase from interpreting it.

### Coverage and order

| Current sequence | What works | Suggested change |
| --- | --- | --- |
| [Classical methods and language models](../../04/lecture_04.md#L59), tokens, normalization, stems and lemmas | The case and stopword cautions build on string cleaning in DataSci 217. | Follow “No chest pain” through normalization. Show which token disappears. Retain the original note beside any cleaned copy. |
| [Parts of speech](../../04/lecture_04.md#L271), entities and regular expressions | A named entity and a structured measurement need different tools. | Move the negation and uncertainty examples here. Ask whether the finding is present, denied or possible. |
| [Counts](../../04/lecture_04.md#L530), term weighting, word sequences, vectors, similarity and pipelines | The heatmap makes the document by term matrix concrete. | Carry those same three notes through cosine similarity. End with the consequences for finding related notes. |

### Two errors worth teaching

The [pressure pattern](../../04/lecture_04.md#L497) returns both `120/80` and `01/15` from the supplied note. The pattern also finds a pressure in the [final example](../../04/lecture_04.md#L862) containing only a date. Show both matches, then require a BP label in these examples. The [negation pattern](../../04/lecture_04.md#L774) requires an intervening word. It misses “denies chest pain” but matches “no acute chest pain.” These two failures make good tests of a rule’s limits.

The [cosine example](../../04/lecture_04.md#L728) reverses the nearest pair. For the printed inputs, [default TF-IDF](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) in scikit-learn 1.10.0 gives these scores.

| Pair | Printed | Recalculated |
| --- | ---: | ---: |
| Chest pain and chest discomfort | 0.35 | 0.212 |
| Chest pain and headache | 0.11 | 0.236 |
| Chest discomfort and headache | 0.11 | 0.147 |

The first pair’s Jaccard score is 3/13, about 0.23. Shared words like “of” matter in this small collection. The [five point plot](../../04/lecture_04.md#L705) uses a different collection. Label it separately or use a three by three heatmap.

The earlier [three notes](../../04/lecture_04.md#L618) make an even stronger example. Fit once, then transform the query “chest pain” with that vocabulary. The matching report scores 0.745, the denial 0.679 and the headache 0. A useful search can retrieve a denial. Determining whether the patient reported pain requires a separate judgment.

### What a vocabulary cutoff changes

Change just one setting from the [reference card](../../04/lecture_04.md#L608) at a time. First remove words occurring in fewer than two notes. Then remove words in every note. Refit the vocabulary and transform the same query each time.

| Note | Default | `min_df=2` | Also `max_df=0.9` |
| --- | ---: | ---: | ---: |
| Patient reports chest pain | 0.745 | 0.745 | 0.816 |
| Patient denies chest pain | 0.679 | 0.877 | 1.000 |
| Patient reports headache | 0.000 | 0.000 | 0.000 |

Removing “denies” reverses the ranking. Removing “patient” then makes the denial point in exactly the same direction as the query. Try “headache” next. The filtered query has no terms left. Report that condition before ranking the three zero scores. The [geometric interpretation](../../04/lecture_04.md#L711) requires nonzero vectors.

Adapt the word order comparison from [Sebastian Raschka’s visual guide](https://magazine.sebastianraschka.com/p/classifier-history-and-jev) for [these notes](../../04/lecture_04.md#L553). Compare “denies chest pain, reports fatigue” with “reports chest pain, denies fatigue.” Both have identical word counts. The bigrams “denies chest” and “reports chest” distinguish them. Record the status of each finding separately. One status per note cannot describe both.

### Length and emphasis

The [normalization snippet](../../04/lecture_04.md#L215) turns `120/80` into `12080` and `0.5mg` into `05mg`. Extract measurements from the original text. Normalize a separate copy for search.

Keep one short route through the whole problem. The [500mg comparison](../../04/lecture_04.md#L134) shows why a token depends on its use. Give the verb and adjective distinction before lemmatizing every word as a verb at line 264. Pair the [two negation illustrations](../../04/lecture_04.md#L766) with extraction. Declining treatment and denying symptoms both include “no” but modify different claims. Also ask whose condition the note describes.

The count heatmap and IDF bars already share six terms. Follow them immediately with similarity, then introduce static vectors as an alternative. When a vocabulary becomes classifier input, learn it from training notes only. This anticipates Lecture 05 without requiring supervised learning here.

The [entity screenshot](../../04/lecture_04.md#L376) shows a news story and tags “Fired” as a place. Keep it as an error spotting exercise and relabel the image. In the [NLTK pipeline](../../04/lecture_04.md#L803), extract names from the original text before lowercasing and filtering. Otherwise the example loses John Smith.

The final block carries both theory and two complete implementations. Preserve the comparison and the [spaCy attributes](../../04/lecture_04.md#L875). Put the full parallel pipelines in [BONUS](../../04/BONUS.md) and explain how [trained components](https://spacy.io/usage/processing-pipelines) determine available labels. Keep phrase features in class. Counts lead naturally to classifier inputs in Lecture 05 and to learned representations in Lecture 07. Keep Regex Golf and Synonym Date. Comics 1319, 1987 and 1838 repeat DataSci 217.

[Open lecture 04](../../04/lecture_04.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-05">

## 05 · Classification

Keep the model survey and use one set of scores to distinguish ranking, decisions and the cost of mistakes.

### Coverage and order

DataSci 217 introduces logistic regression, validation, baselines, trees, boosting and thresholds. Students have seen the mechanics. Choosing between two defensible classifiers is the next step. Lecture 04 supplies features. Its note about chest pain might contain a denial. Define the target as an explicit report of pain before asking a model to predict it.

| Current section | Strength to preserve | Suggested order |
| --- | --- | --- |
| [Metrics](../../05/lecture_05.md#L75), reports, ROC, splits and cross validation | The report makes rare classes visible. The four ROC scores fit on one slide. | Define a labeled example and a score. Show a cutoff, the resulting counts, then the formulas. |
| [Model families](../../05/lecture_05.md#L403) and unsupervised alternatives | The logistic curve and forest illustration explain distinct ways to score a case. | Compare a simple baseline, logistic regression, a forest and one boosted model on common validation rows. |
| [Failure modes](../../05/lecture_05.md#L594), interpretation and preparation | Label quality, shift and confusable classes deserve a full discussion. | Bring the split and learned preprocessing rules forward. End by investigating which errors changed and why. |

### The same accuracy buys different results

Sort the [four existing scores](../../05/lecture_05.md#L191) in descending order. They are 0.80, 0.40, 0.35 and 0.10. The true labels in that order are 1, 0, 1 and 0.

| Flag scores at or above | Reviews | Positives caught | False alarms | Misses | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.50 | 1 | 1 | 0 | 1 | 75% |
| 0.40 | 2 | 1 | 1 | 1 | 50% |
| 0.35 | 3 | 2 | 1 | 0 | 75% |

A second review finds a false alarm. The third catches the missed case. Ranking stays fixed and ROC AUC remains 0.75. The highest F1 among these rows is 0.80 at 0.35. That policy needs three reviews. If the team can handle only two, compare positives found in the top two on identical validation cases. The [comparison loop](../../05/lecture_05.md#L397) scores F1 using each model’s default decision rule. It cannot answer the capacity question.

For a follow up, square the four scores. Ranking and the top two stay unchanged. A cutoff of 0.35 now flags just one case. Log loss increases from 0.472 to 0.683. Reuse this contrast beside [the calibration warning](../../05/lecture_05.md#L206). Pick the [decision rule on validation cases](https://scikit-learn.org/stable/modules/classification_threshold.html) before examining test results.

The [matrix illustration](../../05/lecture_05.md#L81) leads with the positive class. The [code](../../05/lecture_05.md#L123) orders class 0 first. Label both axes with actual classes and keep the same orientation throughout. The existing three class report then extends the binary example naturally.

### What must precede model comparison

* The [split tip](../../05/lecture_05.md#L242), [closing checklist](../../05/lecture_05.md#L886) and [Lecture 06 refresher](../../06/lecture_06.md#L167) all prescribe stratification. State one rule throughout. For new patients, [keep each patient’s rows together](https://scikit-learn.org/stable/modules/cross_validation.html). For future visits, hold out later dates and check when labels become available. Preserve class proportions only when compatible with those boundaries.
* Move [the leakage warning](../../05/lecture_05.md#L880) before cross validation. Fit scaling, vocabulary and any resampling inside each training fold. Name the inputs to the comparison loop as development data. Reserve the final test for the selected procedure.
* Keep [target encoding](../../05/lecture_05.md#L767) alongside input encoding. A class code can be decoded after prediction. A category such as site needs a representation that avoids inventing a numerical order.
* The [random labels](../../05/lecture_05.md#L289) are useful as a chance comparison. Show the variation between folds directly. Twice their standard deviation gives no general confidence guarantee.

### Why the same rule can produce a different queue

Keep the spinner pictures. Add numbers to the [prior probability shift](../../05/lecture_05.md#L634) using the setup on [DataSci 224 slide 20](../Datsci224_2026/Week4/week4.pdf#page=20). The slide labels one prevalence 5% but substitutes 10% in its formula. Use 1,000 cases, 80% sensitivity and a 30% false positive rate throughout.

| Prevalence | True alerts | False alerts | Precision |
| --- | ---: | ---: | ---: |
| 5% | 40 | 285 | 12.3% |
| 20% | 160 | 240 | 40.0% |

Keep the cutoff and both conditional rates fixed for this illustration. Explain how the larger pool of negative cases changes the number of false alerts. This example can replace a list of shift definitions.

At the [supervised learning transition](../../05/lecture_05.md#L211), ask students who names the categories. Classification predicts a known label. Clustering proposes groups that still need interpretation. Keep the distinction here and the clustering details in BONUS.

The [forest diagram](../../05/lecture_05.md#L451) describes majority voting. [Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) averages tree probabilities. With estimates 0.57, 0.17 and 0.63, two trees favor the positive class. The mean is about 0.46, so the forest favors the negative class.

### Length, visuals and current tools

At 903 lines and 36 images, the pressure comes from competing implementations. Preserve the fidget spinner sequence, the humor about the data science police and the discussion of dataset shift. Comics 1885, 2048 and 605 repeat DataSci 217. Keep the pictures that explain errors.

The [logistic card](../../05/lecture_05.md#L426) lists `penalty`. The [scikit-learn 1.10 API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) uses `alpha` and `l1_ratio`. A basic fit and score need neither setting. The [SHAP snippet](../../05/lecture_05.md#L679) requests bars while the caption describes a [beeswarm](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/beeswarm.html). Show one matching output and distinguish model attribution from cause.

The [actual illustration](../../05/lecture_05.md#L695) is a [waterfall for one prediction](https://shap.readthedocs.io/en/latest/generated/shap.plots.waterfall.html). Shell weight contributes +1.42 to the model output. That is worth explaining on its own terms. A two row training example gave all zero attributions with XGBoost 3.5.0 and SHAP 0.54.1. Prefer the existing figure with its baseline and units explained. The [alternative library](../../05/lecture_05.md#L720), eli5 0.16.0, failed to import with scikit-learn 1.10.0. Its install details add little here.

Keep the forest versus boosting distinction. [BONUS](../../05/BONUS.md) already covers boosting options and synthetic oversampling. Interpolating binary indicators can produce fractional values. Explain [mixed categorical inputs](https://imbalanced-learn.org/stable/over_sampling.html) there. The [Keras example](../../05/lecture_05.md#L559) can become a short mention. Sigmoid and log loss already provide the connection to learning weights in Lecture 06.

[Open lecture 05](../../05/lecture_05.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-06">

## 06 · Neural networks

Use the existing PyTorch example to explain what changes during training. Preserve the pictures, the tank parable and the comparison with simpler classifiers.

### Coverage and order

DataSci 217 introduces neurons, epochs, validation loss and a Keras fit. Lecture 05 connects probabilities to log loss. The opportunity here is to open up that fitting step and show which failure each diagnostic can reveal.

| Current block | Keep | Recommended change |
| --- | --- | --- |
| [Biology, bias, neurons and approximation](../../06/lecture_06.md#L39) | The short analogy, paired weather photos and weighted sum diagram | Bring the [activation plot](../../06/lecture_06.md#L157) forward. At −2, ReLU gives 0 and sigmoid gives 0.12. Both are in range. At +2, the values are 2 and 0.88. Which function stays within probability bounds for every input? |
| [Activation, loss, gradients, preparation and Keras](../../06/lecture_06.md#L137) | The four learning steps, learning rate, overfitting curves and dropout | Put one batch through those steps. Compare training and validation curves before selecting an intervention. |
| [Dense layers, convolution, recurrence, embeddings and saving](../../06/lecture_06.md#L386) | How the structure of the input informs the architecture | Compare dense and convolutional errors. Finish with a short example of sequence order and embedding lookup. |

### One framework, several decisions

Borrow the progression from [DataSci 224 slides 15 through 18](../Datsci224_2026/Week7/week7.pdf#page=15). Draw the weighted sum from Lecture 05, then its sigmoid, then one hidden layer. What happens if both layers use only weights and biases? For a single input, doubling and adding one, then tripling the result, gives `6x + 3`. A single layer can already do that. Now insert ReLU between them and try −2 and +2. The change in slope gives the activation a purpose.

The [current PyTorch loop](../../06/lecture_06.md#L705) explains the distinction between calculating a gradient and applying it. Move the four calls next to [backpropagation](../../06/lecture_06.md#L196). Retain TensorFlow and [Keras](https://keras.io/getting_started/) in a short orientation for readers who recognize `fit`. Keras supports multiple backends. The reason to prefer PyTorch here is continuity with vision in Lecture 09.

| Student question | Operation | What to inspect |
| --- | --- | --- |
| What enters the network? | Put `nn.Flatten()` before [the first linear layer](../../06/lecture_06.md#L714). | `[32, 1, 28, 28]` becomes `[32, 784]`. Without flattening, the last dimension is 28. |
| What comes out? | `model(inputs)` | Ten raw class scores per image, called logits. |
| How wrong was it? | [`CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) | For this example use 32 integer class IDs. Pass the raw scores directly. |
| Which way should weights change? | Clear gradients, then call `loss.backward()` | The gradients describe sensitivity. The parameters have yet to change. |
| What actually changed? | `optimizer.step()` | Compare one weight before and after the step. |

For binary classification, show where the sigmoid went using [`BCEWithLogitsLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html). During validation, [`eval()` and disabled gradients](https://docs.pytorch.org/docs/stable/notes/autograd.html) have separate jobs. One changes behavior such as dropout. The other avoids recording operations for differentiation.

### Two failures that need different remedies

Three details matter whichever framework stays. The [vanishing gradient explanation](../../06/lecture_06.md#L145) should describe multiplication of local derivatives along a path. Small activations alone do not explain it. At [50% dropout](../../06/lecture_06.md#L444), [Keras scales surviving values during training](https://keras.io/api/layers/regularization_layers/dropout/). An input of one becomes zero or two in training and stays one at inference. Finally, an epoch is one pass through the training set. Improvement after every pass is possible but never guaranteed.

The [overfitting curves](../../06/lecture_06.md#L255) explain early stopping. The [weather parable](../../06/lecture_06.md#L57) explains why those curves can look excellent while the model learns the wrong cue. Retain its caveat about the story’s origins.

| Hypothetical rule “sunny means tank” | Sunny | Cloudy |
| --- | --- | --- |
| Tank present | Correct | Miss |
| Trees only | False alarm | Correct |

Testing only sunny tanks and cloudy trees gives 100% accuracy. Sampling all four cells equally gives 50%. The missing comparison requires new validation examples. More dropout cannot tell us how the model handles cloudy tanks.

The [PyTorch snippet](../../06/lecture_06.md#L726) shows one pass. The [Keras model](../../06/lecture_06.md#L411) also includes dropout and a second hidden layer. Calling them the same model makes it easy to mistake architectural differences for framework effects. Keep one architecture and preserve the validation history. [Toronto’s handwritten digit example](https://www.cs.toronto.edu/~lczhang/360/lec/w05/overfit.html) makes the divergence between training and validation visible. Mark the selected epoch directly on both curves.

The [checkpoint](../../06/lecture_06.md#L663) chooses validation accuracy while stopping restores the lowest validation loss. Different epochs can win. Choose one criterion or explicitly distinguish the two saved results. The [PyTorch checkpoint guide](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html) also distinguishes saving weights for prediction from keeping optimizer state for resuming training.

### Length and handoff

The first break comes at line 135. The final block spans 368 lines. Bring the simple dense example forward and keep extensive gates, callbacks and approximation theory in [BONUS](../../06/BONUS.md). Approximation capacity cannot guarantee successful training or generalization. Fix the [ten target columns](../../06/lecture_06.md#L295) followed by [three outputs](../../06/lecture_06.md#L321) if the old examples remain.

Flattening preserves values in a fixed order. Convolution explicitly reuses local filters. The [six handwritten eights](../../06/media/digits_confused_pair.png) show two cases only the CNN gets right, one only the dense model gets right and three shared misses. These selected errors cannot establish overall accuracy. Those images are 8 by 8, so label them separately from the 784 input example. Keep Optimization and Tasks. Comics 1838 and 2173 repeat DataSci 217.

The [orange patch](../../06/media/digits_patch.png) provides a compact worked convolution. Its left column contains 8, 0 and 0. The right column contains 16, 16 and 16. A filter with three identical rows `[−1, 0, 1]` gives `(48 − 8) / 16 = 2.5` on pixels scaled by 16, with zero bias. Reuse the weights one position over. That is the point of a shared filter.

Preserve the [two blood pressure histories](../../06/lecture_06.md#L536). A reading of 180 follows either 120 or 175. Ask what a model must retain to distinguish a rise of 60 from a rise of five. The transition currently implies earlier networks treat pixels independently, despite the [shared filter](../../06/lecture_06.md#L461). Contrast a spatial neighborhood with a state updated across time. Gating helps a network retain information, without guaranteeing a solution to vanishing gradients.

Retain [embedding lookup](../../06/lecture_06.md#L584) before attention. In “reports pain” and “denies pain,” the same ID for “pain” selects the same initial vector. Lecture 07 can then ask how the preceding token changes its representation. Replace the [claim about a score of 0.87](../../06/lecture_06.md#L622) with a calibration question. Among comparable validation examples scoring near 0.87, how often did the outcome occur?

The strongest reason to retain Keras is familiarity from 217. Limit the cost of switching by showing the four operations above, without adding class definitions or a second training loop. The [final comparison](../../06/lecture_06.md#L741) should treat dataset size as a clue. Compare validation performance and complexity against a simpler baseline before recommending a network.

[Open lecture 06](../../06/lecture_06.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-07">

## 07 · Transformers and language models

Keep the architecture lesson. Give each block a distinct question about what the model can do with text.

### Coverage and order

| Block | Existing strengths | Suggested order |
| --- | --- | --- |
| [Architecture](../../07/lecture_07.md#L83) | Ambiguous pronouns, the query, key and value diagram and microGPT give three levels of explanation. | Start with a token ID and a learned vector from Lecture 06. Add position, attention and the next token prediction. Contrast training with generation. |
| [Embeddings and adaptation](../../07/lecture_07.md#L214) | The small clinical search connects words to ranked documents. | Distinguish a token lookup, a contextual token vector and a pooled sentence vector. Compare search results before discussing indexes. |
| [Prompting and APIs](../../07/lecture_07.md#L416) | Examples, delimiters, grounding and structured answers all deserve space. | Compare instructions alone with worked examples. Check the answer, then ask whether the remaining failure calls for different context or different weights. |

The opening block carries almost half the prose. Keep one timeline and the architecture diagrams. Treat model family trees and size comparisons as dated illustrations. The [parameter plot](../../07/lecture_07.md#L343) gives little help choosing a model for the task. The [Transformer Explainer](https://poloclub.github.io/transformer-explainer/) lets students inspect one prediction instead.

### Fix the worked attention example

Reuse the [weighted sum from Lecture 06](../../06/lecture_06.md#L109) before the matrix notation. A query `[1, 2, 0, 0]` compared with key `[2, 2, 0, 0]` gives `1 × 2 + 2 × 2 = 6`. Keys `[2, 1, 0, 0]` and `[0, 1, 0, 0]` give 4 and 2. The [matrix product](../../07/lecture_07.md#L136) computes these comparisons for all queries together. Four dimensions preserve the original divisor of two.

The [printed dot products](../../07/lecture_07.md#L117) give scaled scores of 56, 48 and 39. Subtracting the maximum before exponentiating preserves the weights and avoids unnecessary overflow.

| Illustration | Scaled scores | Softmax weights |
| --- | --- | --- |
| Current calculation | 56, 48, 39 | 0.999665, 0.000335, about 0.00000004 |
| Suggested illustration of blending | 3, 2, 1 | 0.665, 0.245, 0.090 |
| First token in a causal decoder | Only the first position is visible | 1, 0, 0 |

For the middle row use dot products 6, 4 and 2 with the same divisor. Change the weighted sum too. The [NumPy function](../../07/lecture_07.md#L126) illustrates unmasked attention. A GPT can score known training positions in parallel while masking later tokens. Generation adds tokens successively. The pronoun examples are motivations. Some remain genuinely ambiguous.

The [DataSci 224 attention sequence](../Datsci224_2026/Week9/week9.pdf#page=26) pairs a heatmap with a question about interpretation. [Jain and Wallace](https://aclanthology.org/N19-1357/) found substantially different attention patterns could yield similar predictions in the models they studied. Keep the heatmap to explain how values mix. Ask what other evidence would support a claim about why a model answered as it did.

The [microGPT card](../../07/lecture_07.md#L202) gives each head 16 dimensions. [The source](https://karpathy.github.io/2026/02/12/microgpt/) splits 16 dimensions across four heads, giving four each. Keep the diagram and correct the card.

### A fair comparison of retrieval methods

The [three clinical notes](../../07/lecture_07.md#L287) support two different queries. For “troponin,” default word TF-IDF gives the second note 0.408 and both others zero. For “cardiac symptoms,” the query has no terms in the vocabulary. Report that condition before ranking tied records. Define what counts as a symptom before inspecting results.

Keep the documents, relevance labels and both queries fixed when comparing word counts with dense embeddings. The [Chroma example](../../07/lecture_07.md#L318) changes the corpus. A vocabulary miss alone cannot tell us which method retrieves better evidence. For longer notes, [the selected MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) truncates after 256 word pieces by default. Moving an otherwise identical sentence past that limit can hide the answer. Carry a record ID and excerpt location into Lecture 08.

Keep exact cosine search for a small collection. Move index options and provider variations to [BONUS](../../07/BONUS.md). [Sentence Transformers](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) distinguishes queries from documents for models trained with that distinction.

### Make the prompt examples testable

The [few shot examples](../../07/lecture_07.md#L447) request extraction but supply diagnoses the writer never named. Keep the note format. Change the expected responses so students see when to abstain.

| Text already in the lecture | Expected status | Acceptable evidence |
| --- | --- | --- |
| Acute myocardial infarction suspected | Suspected | The quoted phrase including “suspected” |
| Chest pain radiating to left arm, elevated troponin | Diagnosis unstated | No explicit diagnosis span |

Compare instructions alone and worked examples on the same unseen notes with identical output fields. Count unsupported diagnoses, missed mentions and invalid responses independently. Use the same standard for [grounding](../../07/lecture_07.md#L486) and [JSON](../../07/lecture_07.md#L538). If the text omits the diagnosis, allow an empty diagnosis field and preserve the quoted observations. Coding a diagnosis poses a different task.

Replace the [promise of improved reasoning](../../07/lecture_07.md#L503) with one independent check. The [five item list](../../07/lecture_07.md#L509) has ten distinct unordered pairs. Compare the returned set against those pairs. A repeated pair can hide a missing one even when the response contains ten rows. That check establishes coverage only. [Schema enforcement](https://developers.openai.com/api/docs/guides/structured-outputs/) can constrain output shape while factual errors remain.

### Where Lecture 08 begins

The [clinical API examples](../../07/lecture_07.md#L561) should identify their data as fictional. Link to [UCSF guidance](https://ai.ucsf.edu/considerations-using-generative-ai) for actual records. [OpenAI’s deprecation schedule](https://developers.openai.com/api/docs/deprecations/) lists January 14, 2027 for `gpt-4o-mini`. Keep model selection in one place. If retaining Chat Completions, the [current parameter](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) is `max_completion_tokens`.

The [GPT training snippet](../../07/lecture_07.md#L365) uses the same text as input and prediction targets. It teaches continued language modeling. It supplies no labeled extraction answers. Keep this objective distinction in class. Move Trainer setup to BONUS and [ignore padded target positions](https://huggingface.co/docs/transformers/model_doc/gpt2) during training.

Keep one request showing instructions, the user’s question and the source document. [Instruction persistence depends on the API](https://developers.openai.com/api/docs/guides/prompt-engineering/). The [Responses guide](https://developers.openai.com/api/docs/guides/migrate-to-responses/) provides a current example without requiring a second provider walkthrough. Keep Similarities. Standards repeats comic 927 in DataSci 217. Lecture 08 can now ask who assembles each request, selects evidence, calls tools and verifies completion.

[Open lecture 07](../../07/lecture_07.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-08">

## 08 · LLM applications and workflows

Keep the agent loop. Organize the lecture around three decisions students will face even when the software changes.

1. What work belongs in ordinary code, and what benefits from a model?
2. What information should the model see, and who supplies it?
3. Who chooses the next action, and what evidence justifies stopping?

### Coverage and proposed sequence

The [opening decision card](../../08/lecture_08.md#L98), [failure examples](../../08/lecture_08.md#L107), [literature search](../../08/lecture_08.md#L215) and [closing argument for domain expertise](../../08/lecture_08.md#L751) are strengths. The first block spends over 1,100 prose words getting from task selection to agents. Students encounter `run_tool` well before function calling. They see fixed workflows only after agents, retrieval and MCP. Changing the order would do more than expanding the framework list.

| Proposed block | Material already here | What students should decide |
| --- | --- | --- |
| Choose the simplest adequate application | Task selection, testing, BMI, [workflow diagram](../../08/lecture_08.md#L580), [validation](../../08/lecture_08.md#L649) | Can ordinary Python answer this? Is one constrained request enough? What can a reviewer check? |
| Supply evidence and evaluate the answer | Lecture 07’s prompting and search, [retrieval](../../08/lecture_08.md#L345), [tool calls](../../08/lecture_08.md#L445), protocol overview | Which facts need to be fetched, which examples clarify the task, and what should happen when evidence is missing? |
| Choose who controls the sequence | [Agent loop](../../08/lecture_08.md#L204), routing, approval, stopping, specialist patterns | Is the next operation known in advance? If it depends on the result, who chooses from the allowed actions? |

A smaller revision could keep the current three blocks. Introduce the workflow diagram just before [the agent comparison](../../08/lecture_08.md#L188), explain one tool request there and revisit it after retrieval. The fuller reorder is preferable because it lets students solve the same problem with fewer moving parts first.

### Teach the harness through an actual decision

A **harness** is the application code around a model. It assembles context, exposes selected tools, checks proposed actions, manages state and decides when execution ends. A **workflow** follows a sequence or branches specified in code. In an **agent** loop, the model chooses subsequent actions within limits the application enforces. Both can use tools. The [course collection’s harness reading](https://earendil.com/posts/what-is-a-harness/) and [workflow comparison](https://www.anthropic.com/engineering/building-effective-agents) supply complementary perspectives.

The [BMI example](../../08/lecture_08.md#L289) is a good counterexample to unnecessary autonomy. With 75 kg and 1.75 m, ordinary code returns 24.5. Missing units require clarification. A model might extract the inputs from text. The formula, unit check and missing value policy should stay in code.

Use the existing literature search for the harder case. Suppose a reviewer wants studies involving children. For this fictional comparison, give both approaches the same collection, eligibility criteria, first query, two searches and up to three results per search. Only the choice of the second query changes.

| Decision | Fixed search workflow | Bounded agent |
| --- | --- | --- |
| Initial evidence | Records A, B and C concern adults. | Same records and same question. |
| Next operation | Code adds the predefined term “pediatric.” | The model selects an age term from a returned abstract. |
| What the harness allows | Check scope and arguments before the second lookup. | Enforce exactly the same rules and remaining call limit. |
| Outcome | Cite D if eligible, with its supporting excerpt. | Apply the same test. Either approach could find D. |

Compare eligible studies found, unsupported inclusions, calls and cost on the same questions. Count papers, so two passages from D still represent one paper. A retry with a predetermined query is a workflow. The choice of the next action distinguishes the two approaches.

### When the loop ends

In the [current loop](../../08/lecture_08.md#L259), a reply with no tool requests returns immediately. One [turn](../../08/lecture_08.md#L264) can also issue several calls. The loop can spend its final turn retrieving D, then discard the evidence in favor of “Max steps reached.” Ask students what the application may report in each case.

| Evidence in the call record | Defensible outcome |
| --- | --- |
| No search ran | The search is incomplete. |
| A lookup failed | Identify the failed lookup and any partial results. |
| Both searches completed with no eligible record | No eligible record appeared in those results. |
| D arrived on the final allowed call | Preserve D and its source. Mark any unfinished eligibility review explicitly. |

Adapt the tool evaluation example on PDF page 316 of Antonio Gulli’s *Agentic Design Patterns*. Two identical citations can come from different histories. Check that a successful lookup actually returned the cited passage. Apply the remaining call limit before each dispatch. Replace the planner and reflector inventory with this table.

### Broaden prompting without losing the distinction between inputs and training

Lecture 07 teaches how to frame a request. Here, trace how [context is assembled](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) across requests. Show one change at a time.

| Source | Example for the search | Who controls it |
| --- | --- | --- |
| System or developer instructions | Cite record IDs and flag missing evidence. | The application supplies standing rules using the provider’s supported roles. |
| User request and attachments | A question, age range and uploaded eligibility criteria | The person defines the task. Treat attached text as evidence. |
| Agent instructions | Search for eligible studies and return a candidate list. | The harness selects [instructions for this agent](https://openai.github.io/openai-agents-python/agents/). “Agent” need not be a separate message role. |
| Worked examples | One eligible abstract and one near miss with expected labels | A designer chooses demonstrations, keeping evaluation cases separate. |
| Conversation and saved state | Previously reviewed IDs, unanswered questions and search budget | The harness decides what persists, what to summarize and what stays private. |
| Tools and results | A search definition, permitted arguments, returned titles and abstracts | The model can request an action. Code grants access and supplies results. |
| Response format | A status, record IDs and supporting text | The schema constrains form. Evidence checks determine support. |

[Harness Engineering 101, chapter 12](https://github.com/IsuruMaduranga/harness-engineering-101/blob/main/src/12-debugging-the-array.md) suggests a useful check. Put the retrieved record beside the exact request sent to the model. Suppose the record contains “adults only” but the assembled request drops that line. Repair the lost evidence before revising instructions or collecting training examples.

Prompt design includes much of what students see here. [Local application state](https://openai.github.io/openai-agents-python/context/) can also remain outside the model’s input. Permissions and stopping limits require executable checks. Fine tuning changes learned parameters or adapters. These distinctions explain why an improved prompt cannot repair every failure.

### Diagnose the failure before choosing a technique

| Observation | First change to compare | Evidence of improvement |
| --- | --- | --- |
| The correct abstract never reaches the model | Change the query, chunk boundaries or search method. | More known eligible IDs among the first few results. |
| The abstract is visible but the age rule is ambiguous | Clarify the instructions and add a contrasting example. | Fewer unsupported inclusions on new cases. |
| A stable labeling convention still fails across many representative cases | Compare supervised fine tuning with the best prompt using the same evidence. | Better held out labels at acceptable cost and latency. |
| Eligibility rules change every month | Retrieve the applicable version and include its date. | Decisions cite the correct version. |
| A tool repeats the same search | Detect repeated arguments, limit retries and record why execution stopped. | Fewer wasted calls with no loss of qualifying evidence. |

The [initial examples](../../08/lecture_08.md#L149) are useful for developing a prompt. Keep a separate evaluation set after turning failures into examples. Compare the simplest working baseline with each refinement on the same cases. Track missing evidence, unsupported claims, tool failures, time and cost per acceptable answer. Inspect a [record of calls and results](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents) alongside the final answer.

### Technical corrections that affect the lesson

* The [framework table](../../08/lecture_08.md#L733) still links to [Agent Builder, retired November 30, 2026](https://developers.openai.com/api/docs/guides/agent-builder). The [deprecation schedule](https://developers.openai.com/api/docs/deprecations/) lists December 11, 2026 for `gpt-5-mini`, used at lines 407 and 560. Compare measured cost per accepted result instead of the fixed price ratios at line 141.

* [Retrieval](../../08/lecture_08.md#L396) restarts IDs at `doc_0` in every batch and discards IDs when assembling context. Use a stable source identifier, revision and excerpt location. Check that reordering the records preserves the citation. Separate [untrusted evidence from application instructions](https://developers.openai.com/api/docs/guides/agents/guardrails-approvals). The application must still enforce tool permissions.
* The [typed validator](../../08/lecture_08.md#L660) accepted a fixed response claiming chest pain for “Patient denies chest pain.” The same empty allergy list can mean explicitly denied, unconfirmed or unmentioned. Preserve status and source text through the [three step chain](../../08/lecture_08.md#L565). Compare with a single extraction before adding steps.
* The [pattern check](../../08/lecture_08.md#L617) missed a synthetic name and date of birth. Treat it as three examples of pattern matching. Avoid implying this establishes deidentification or that local hosting alone establishes privacy. Keep examples fictional and point to [UCSF guidance](https://ai.ucsf.edu/considerations-using-generative-ai).
* The [provider switch](../../08/lecture_08.md#L286) changes the endpoint alone. The [Python client](https://github.com/openai/openai-python/blob/main/src/openai/_client.py) can then pick up `OPENAI_API_KEY` for a different service. Remove this override from the example. If keeping the provider comparison, pair the [OpenRouter endpoint and credential](https://openrouter.ai/docs/quickstart) as in [Lecture 07](../../07/lecture_07.md#L590), and use the asynchronous client required by the SDK. Avoid relying on an environment default when switching providers.
* The [report class](../../08/lecture_08.md#L295) introduces an unfamiliar Python pattern. Explain that each field declares a name and type the application can check. Ask what happens if a measurement is missing but every field is mandatory. A distinct incomplete response gives the model an honest way to stop.
* [Function requests and structured responses](../../08/lecture_08.md#L445) have distinct [API controls](https://developers.openai.com/api/docs/guides/structured-outputs/). The [Agents SDK client](https://openai.github.io/openai-agents-python/config/) expects an asynchronous client. [Turn limits](https://openai.github.io/openai-agents-python/ref/run/) count model turns. A turn can request several tools. A limit or refusal needs a distinct outcome from success.
* [MCP](https://modelcontextprotocol.io/docs/learn/architecture) connects clients and servers offering tools, resources and prompt templates. It does not choose the application’s trust policy. Label [configuration](../../08/lecture_08.md#L489) by client. Several [listed server examples](https://github.com/modelcontextprotocol/servers-archived) are archived.

### Space and visuals

Keep the search loop, routing diagram and AI Methodology comic. Move the “No crime” sign beside guardrails. Replace the [product landscape](../../08/lecture_08.md#L186) and repeated structured output graphic with the search comparison and a result carrying its source ID. The prompting taxonomy, client configuration and framework table occupy roughly 400 words together. Move those details to [BONUS](../../08/BONUS.md). Bring its stopping rules and evidence checks into the lecture. Keep parallel work and delegation as contrasting patterns, with specialist implementation optional.

[Open lecture 08](../../08/lecture_08.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-09">

## 09 · Computer vision

Keep vision after neural networks and transformers. Its distinctive question is what kind of image evidence the application needs.

### Coverage and order

| Current block | Preserve | Recommended emphasis |
| --- | --- | --- |
| [Pixels, formats, CNNs and loaders](../../09/lecture_09.md#L60) | X rays, pathology, DICOM metadata, image shapes and augmentation pictures | Preview the three output types first. Move tensor shapes before the first convolution and patient grouping before splitting. |
| [Transfer learning and evaluation](../../09/lecture_09.md#L416) | The backbone and head diagrams explain which weights change. | Give this short middle block more room. Compare frozen features with partial adaptation using the same patients. |
| [Detection, segmentation and advanced topics](../../09/lecture_09.md#L562) | Boxes, masks, overlap, the U-Net illustration and the link between patches and tokens | Show when a correct box still gives a wrong area. Keep one detector and one mask. Leave package alternatives for reference. |

Lecture 06 supplies weights, gradients and convolution. If the proposed PyTorch introduction goes ahead, reuse its training steps here. Keep the compact loop as a reference until then. Lecture 07 makes the vision transformer illustration intelligible. A patch now plays the role of a token.

### Separate three kinds of evaluation

1. **Who enters each split?** The [patient warning](../../09/lecture_09.md#L530) comes after [random image splitting](../../09/lecture_09.md#L399). For performance on unseen patients, assign every image of a patient to one partition. Show a small table of patient IDs, image IDs and split assignments. Check that the sets of patients do not overlap.
2. **What happens to their images?** The example defines [deterministic evaluation transforms](../../09/lecture_09.md#L321) but creates one dataset using random training transforms. The three subsets share that dataset. Use separate dataset views with the assigned patient indices. Turning off shuffling changes order only. A random crop can still remove the finding.
3. **Who gets counted?** Suppose one positive patient has five images, all flagged. Another has one positive image, missed. Image recall is 5/6, about 83%. Patient recall is 1/2 if any flag triggers review. Specify the unit and report the number sent for review. Choose a cutoff using validation cases before final testing.

Both `[9, 10]` and `[0, 2]` give class 1 in the [argmax example](../../09/lecture_09.md#L548). Using the second raw score ranks the first image higher. After checking the class mapping, `outputs.softmax(dim=1)[:, 1]` gives 0.731 and 0.881. The second image now comes first. Ask which patient gets the one available review. Make the patient aggregation rule explicit before comparing sensitivity at a fixed capacity.

### Keep the input and model consistent

* The [grayscale advice](../../09/lecture_09.md#L287) changes normalization without changing the input shape. A three channel convolution still needs three channels. Keep the RGB conversion or adapt the first layer.
* The [epoch loss](../../09/lecture_09.md#L234) weights each batch equally. If 32 images average 1 and the last image has loss 4, the displayed mean is 2.5. With ordinary per image loss, the image mean is 36/33, about 1.09.
* In [SimpleCNN](../../09/lecture_09.md#L172), distinguish the layers created once in `__init__` from the operations applied to each batch by `forward`. The class provides reusable behavior, while Lecture 08’s report class specified expected data fields.
* The [dense layer](../../09/lecture_09.md#L188) after pooling has 25,690,240 parameters including bias. Its input size assumes 224 by 224 images. A small shape table would explain the expense better than another layer catalog.
* Use the [preprocessing supplied with the selected weights](https://docs.pytorch.org/vision/stable/models.html) as the evaluation reference. For new code, [torchvision transforms v2](https://docs.pytorch.org/vision/stable/transforms.html) can apply the same spatial change to images, boxes and masks. Only use changes that preserve the target and laterality.
* The [ResNet example](../../09/lecture_09.md#L489) freezes existing parameters. The [timm shortcut](../../09/lecture_09.md#L512) replaces the head without freezing the backbone. These compare different training policies. Explain that frozen weights and evaluation mode also differ. Batch normalization can still update running statistics during training.
* The [first loop](../../09/lecture_09.md#L218) moves the network before creating its optimizer. Repeat that order after replacing the head. The [evaluation snippet](../../09/lecture_09.md#L545) moves images to the selected device, while the new ResNet remains on the CPU by default. [PyTorch’s module documentation](https://docs.pytorch.org/docs/main/generated/torch.nn.Module.html#torch.nn.Module.cuda) explains why placement precedes optimizer setup.

### A worked bridge from boxes to masks

Adapt the [Sobel illustration](https://tonio73.github.io/data-science/cnn/CnnEdgeDetection-Keras-Part1.html) from [DataSci 224 slide 24](../Datsci224_2026/Week8/week8.pdf#page=24). Show a fixed edge filter beside a learned filter on the same image. Reuse the sliding patch from Lecture 06. Which weights came from a person, and which came from training?

Replace the [detector catalog](../../09/lecture_09.md#L612) with two candidate boxes in separate images. One scores 0.90 and overlaps its annotation by only 0.30 intersection over union. The second scores 0.65 and exactly matches its annotation. The [display cutoff](../../09/lecture_09.md#L644) keeps only the first. Neither score measures agreement with the annotation. Suppressing duplicates makes yet another comparison, between predicted boxes in the same image.

Promote the [four pixel L](../../09/BONUS.md#L117) from BONUS. The tight box covers six pixels. Its box overlap can be perfect. Filling that rectangle overstates target area by 50%. Mask intersection over union is 4/6 and Dice is 8/10. Physical area also requires pixel spacing. The local site build cuts off both [loss formulas](../../09/lecture_09.md#L720) at their vertical bars. Show the two fractions outside the Markdown table.

### Length and visuals

Two [model examples](../../09/lecture_09.md#L664) deserve clearer labels. The [standard YOLO11 detector](https://docs.ultralytics.com/models/yolo11/) uses everyday COCO classes. Applying it to a chest image does not teach nodule detection. Either demonstrate it on a familiar object or explain the labeled adaptation needed first. A two dimensional mask estimates area. Volume requires additional spatial information.

The [U-Net](../../09/lecture_09.md#L770) applies sigmoid while [DiceLoss](https://smp.readthedocs.io/en/latest/losses.html) expects logits by default. Use raw outputs here. If keeping a training snippet, pair each image with its mask and construct the optimizer for this model. The earlier classifier loader and optimizer serve different objects.

Half the 828 lines precede the first break. Bring the [windowing illustration](../../09/media/dicom_windowing_example.png) near DICOM to distinguish stored values from displayed intensity. Move detector catalogs and library setup into [BONUS](../../09/BONUS.md), which already contains those sections.

All seven comic images lack alternative text. Link [Pixels](../../09/lecture_09.md#L56) to the [interactive original](https://xkcd.com/1416/) for zooming. The [precision joke](../../09/lecture_09.md#L560) uses precision to mean specificity of a statement. Ask how this differs from positive predictive value before introducing boxes. Treat [the two versions of 1213](../../09/lecture_09.md#L672) as one reveal. Identify the colorized adaptation and include the answer “42” in text after the puzzle. Heatmap repeats DataSci 217.

Keep [Grad-CAM](../../09/lecture_09.md#L814) as a way to investigate suspicious cues such as a scanner label. Avoid implying a heatmap establishes clinical reliability or is universally required. [FDA transparency principles](https://www.fda.gov/medical-devices/software-medical-device-samd/transparency-machine-learning-enabled-medical-devices-guiding-principles) emphasize intended users, context and understandable performance information.

[Open lecture 09](../../09/lecture_09.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-10">

## 10 · A/B testing, causal inference and research design

Preserve Dr. Demetri Pananos’s guest lecture. The missing ingredient is a visible connection between the experiment people agreed to run and the number they use to decide.

### Coverage and order

The [guest slides](../../10/media/ab_testing_lecture.pdf) cover the syllabus topics, including peeking and CUPED. The Markdown is a 404 line companion with one break. Its brevity partly reflects missing worked outputs. Keep the original deck credited and distinguish any new teaching examples from the guest’s results.

| Existing material | Strength | Suggested order |
| --- | --- | --- |
| [Sampling, tests and intervals](../../10/lecture_10.md#L47) | The calculus grades exercise distinguishes individual grades from sample means. | Show the histograms first. Describe approximate normality of sample means with sufficient independent observations and finite variance. Then name the standard error. |
| [Counterfactuals, confounding and randomization](../../10/lecture_10.md#L97) | Mt. Moon makes the missing alternative memorable. Aspirin turns it into a numerical problem. | Restore the five people before introducing assumptions. Use the sign reversal to motivate random assignment. |
| [Running experiments](../../10/lecture_10.md#L223) | The people problem, refunds, guardrails and engineering failures are unusually practical. | Define the outcome, select the analysis and stopping rule, audit collection, then interpret the result. Finish with ways to improve precision. |

### Restore the confounding result

The [R snippet](../../10/lecture_10.md#L173) refers to an absent table. [Slide 21](../../10/media/ab_testing_lecture.pdf#page=21) supplies the following hypothetical data. A one means a headache remains. The observed column reveals one potential outcome per person. The other remains hypothetical.

| Person | Took aspirin | Headache if treated | Headache if untreated | Observed headache |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | 1 | 1 |
| 2 | 0 | 0 | 1 | 1 |
| 3 | 1 | 1 | 1 | 1 |
| 4 | 1 | 0 | 0 | 0 |
| 5 | 0 | 0 | 0 | 0 |

The hypothetical average effect is 2/5 − 3/5, or −20 percentage points. The observed difference is 2/3 − 1/2, or +16.7 points. Cover the two hypothetical columns to show why a group comparison can reverse the sign.

For each fixed treatment `a`, the [identification statement](../../10/lecture_10.md#L194) is `E[Y(a)] = E[Y | A=a]` under the stated assumptions. Random assignment supports exchangeability. Giving eligible units a positive chance of either arm supports positivity. Consistency still requires a well defined intervention. [Hernán and Robins, *Causal Inference: What If*](https://miguelhernan.org/whatifbook) develops these conditions.

For a concrete observational comparison, borrow figures 1 and 2 from [Smith et al.](https://doi.org/10.1002/sim.9234). The first relates preexisting patient characteristics to treatment and outcome. The second compares the distributions of estimated treatment probabilities for patients who did and did not receive a catheter. Where do the groups have few comparable patients? Overlap helps assess the feasibility of a comparison. It cannot establish that every confounder was measured. Keep the estimators in the reading.

### Choose the analysis from the design

Replace the [general endorsement of a z test](../../10/lecture_10.md#L292) with a short branch of the [earlier test selection chart](../lectures_24/10/statistical-tests.pdf). Start by identifying the independent unit, the comparison and the outcome.

| Question | Design and outcome | Starting method |
| --- | --- | --- |
| Did the assignment system follow the planned split? | Counts by arm against a fixed target | Chi square goodness of fit |
| Did the upgrade rate change? | Independent users, binary outcome, adequate counts | [Two proportion test](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportions_ztest.html) and a rate difference interval |
| Did mean revenue per assigned user change? | Independent users, numeric outcome | [Welch comparison](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html) with `equal_var=False` |
| Did the same users change? | Matched numeric or binary responses | [Paired mean differences](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_rel.html) or [McNemar’s discordant pairs](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) |
| Were clinics randomized together? | Patients share a clinic assignment. | Account for clustering in both planning and analysis. |

Pairing alone cannot remove a simultaneous change in policy or season. Keep the proposed before and after rollout at [line 245](../../10/lecture_10.md#L245) as a discussion of what the comparison can establish. Leave the full test family tree and specialized designs in [BONUS](../../10/BONUS.md).

### Decide whether the proposed experiment is informative

On [slide 32](../../10/media/ab_testing_lecture.pdf#page=32), 67,569 historical users over four weeks means about 33,784 per arm with equal allocation. At the displayed 9.93% baseline, the lecture’s approximation gives a detectable change of 0.64 percentage points, about 6.49% relative. The two week row gives 0.93 points. If a gain of 0.50 points matters, neither plan reaches the proposed 80% power for that gain. Ask this before revealing the result.

The historical [planning query](../../10/ab_testing_lecture.qmd#L631) includes exactly 48 hours after signup. The [experiment query](../../10/ab_testing_lecture.qmd#L212) counts upgrades strictly after assignment and strictly before 48 hours. Assignment can occur later than signup. A signup on Monday at noon, assignment on Tuesday at noon and upgrade on Thursday morning qualifies only under the latter definition. Align the start and endpoint for planning. The calculation above illustrates the published inputs.

### Read the actual experiment

The [guest source](../../10/ab_testing_lecture.qmd#L178) ends enrollment and event collection together. An upgrade requires a change from free to paid within two days after assignment. Late entrants can lack full observation. The source also excludes users recorded in both arms. Preserve the original assignment roster for an audit. Report mixed exposures and incomplete windows separately. Wait for complete follow up before interpreting absence as zero. The [window graphic](../../10/media/followup_windows.png) illustrates the distinction if relabeled for upgrades and the exact cutoff rule.

[Slide 34](../../10/media/ab_testing_lecture.pdf#page=34) repeats two users. [FIRST_VALUE](../../10/ab_testing_lecture.qmd#L172) labels rows with their first assignment but retains the rows. Revisit Lecture 03 by distinguishing this operation from selecting one row per user.

[Slides 35 and 36](../../10/media/ab_testing_lecture.pdf#page=35) give 34,603 controls and 34,583 treated users. The reported p ≈ 0.939 describes [retained counts after exclusions](../../10/ab_testing_lecture.qmd#L680). It cannot validate the original allocation or rule out bias from exclusions. Show enrolled, mixed, fully observed and analyzed counts by original arm. The slides alone cannot supply all those counts. The reported rates imply 3,099 and 3,231 upgrades, respectively.

| Quantity from the published rows | Result |
| --- | ---: |
| Control rate | 8.96% |
| Treatment rate | 9.34% |
| Absolute difference, approximate 95% interval | +0.39 percentage points (−0.04 to +0.82) |
| Relative lift, approximate 95% interval | +4.32% (−0.58% to +9.22%) |

The effect estimate is about four extra upgrades per thousand users. The interval also allows a small loss. If launch requires evidence of improvement, retain control. The [interval procedure](https://www.itl.nist.gov/div898/handbook/eda/section3/eda352.htm) describes uncertainty in the effect. It does not predict the range of another experiment. The [figure generator](../../10/generate_figures.R#L71) uses different rates and overlays two axes. Use the slide inputs and a single percentage axis.

### Length and priorities

* Preserve power planning. In the [relative detectable effect formula](../../10/lecture_10.md#L263), define `N` per arm and `σ` as the individual outcome standard deviation. The 2.8 factor assumes a two sided 5% test and 80% power.
* [Peeking](../../10/lecture_10.md#L337) describes two independent halves. At 5% each, the false positive probability is `1 − 0.95² = 9.75%`. A halfway look and a final cumulative look give about 8.31% under the usual two sided normal model. [Sequential methods](https://docs.geteppo.com/statistics/confidence-intervals/analysis-methods/) still benefit from planning for precision.
* Keep [CUPED](../../10/lecture_10.md#L362) in the main lecture. Use returning customers for prior revenue. New signups may lack that history. Correlation 0.5 reduces variance by 25% in the illustration, which reduces standard error by about 13.4%. The chart uses 0.6.
* Trade the delta method derivation for the worked rate comparison. The local site shows raw TeX. Keep the PDF for notation and make the tables readable without it. The comparison of absolute and relative changes prepares Lecture 11.

[Open lecture 10](../../10/lecture_10.md) · [Back to overview](#where-to-start)

</section>

<section id="lecture-11">

## 11 · More data visualization techniques

Keep Elena’s audit as a standalone investigation. Give her one explicit decision rule at the start and return to it after the last chart.

### Coverage and order

DataSci 217 already shows six clinics on shared scales, pooled rates, linked highlighting and gaps in a time series. The new challenge is to make a comparison survive a change of denominator, time window or selected clinic.

| Existing block | Preserve | Suggested emphasis |
| --- | --- | --- |
| [Workload and frequency](../../11/lecture_11.md#L7) | The roster, two clinics and denominator joke | Hold clinic order fixed while changing the units. Then pool the weeks and ask what population each average describes. |
| [Persistence and precision](../../11/lecture_11.md#L50) | Cedar’s change, Bay’s missing week and two estimates of 20% | Show how many observations support each point before introducing uncertainty. Layer a point and reference line on the interval. |
| [Overview and detail](../../11/lecture_11.md#L94) | The evidence behind one selected clinic and the restraint about causation | Highlight the selected clinic in the overview. Filter only the detail. Compare two states with fixed axes. |

The [opening](../../11/lecture_11.md#L5) assumes Lecture 10 taught incomplete follow up. Its current guest text also emphasizes relative lift, while [line 67](../../11/lecture_11.md#L67) assumes an interval for a difference. Keep the local explanation of missing observations. Explain that comparing sites calls for an interval on their difference. The proposed upgrade example in [10](#lecture-10) would make both connections explicit.

### What the graphics teach

* The [paired plots](../../11/media/count_rate.png) already line up by workload. Ask students to find Juniper without reordering the right panel. Two independently sorted rankings would put different clinics on the first row. Clearly separate the [two clinic illustration](../../11/lecture_11.md#L16) from the full release. The latter gives Juniper 223 of 823, or 27.1%.
* Finish the [pooling contrast](../../11/lecture_11.md#L23). Giving each week equal weight gives 54.5%. Giving each appointment equal weight gives 10%. Keep `eligible` in the [aggregation](../../11/lecture_11.md#L42) so readers can inspect omissions. With no observations, show a gap and the eligible count.
* Add a thin row of observed and eligible counts beneath the [weekly panels](../../11/media/weekly_multiples.png). Mark Bay’s week 7 gap. Eight observations out of eight eligible appointments mean low volume with complete coverage. Eight out of 80 suggest a reporting problem. The [detail caption](../../11/lecture_11.md#L98) calls eight observations low coverage without giving the eligible count.
* Label the dashed rule in the [week 16 plot](../../11/media/weekly_intervals.png) “Review threshold, 18 per 100.” Both Juniper and Cedar clear it, so that week alone cannot allocate one audit. The [Wilson examples](../../11/lecture_11.md#L64) give 5.7% to 51.0% and 13.3% to 28.9%. [Statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.proportion_confint.html) returns proportions. Scale both endpoints and the point by 100 before layering them.
* In the [static detail](../../11/media/linked_detail.png), “Selected clinic by week” never identifies Juniper. “8 observed” sits near a point around 30%. With eight observations the possible rates come in steps of 12.5 percentage points. Tie the numerator and denominator to the exact mark before interpreting it. The illustration alone cannot establish which week the label describes.

### Give two similar marks different meanings

Use the [opening table](../../11/lecture_11.md#L16) for a new visualization beyond DataSci 217. Plot the possible rate among all eligible appointments if none, then all, of the unobserved appointments were unconfirmed.

| Clinic | Lowest possible | Observed only | Highest possible |
| --- | ---: | ---: | ---: |
| Harbor | 42/430 = 9.8% | 42/420 = 10% | 52/430 = 12.1% |
| Juniper | 15/54 = 27.8% | 15/50 = 30% | 19/54 = 35.2% |

Juniper leads even in the extremes most favorable to Harbor. Draw a shaded range for unobserved outcomes. Use a separate panel with capped lines for the Wilson example. The first asks what missing records could change in this roster. The second asks how precise a rate estimate is under a sampling model. Label each panel with its population. These examples use different records.

### One practical Altair lesson

The [selection snippet](../../11/lecture_11.md#L121) works with [Altair 6.4](https://altair-viz.github.io/user_guide/interactions/bindings_widgets.html). It leaves scale choice to `weekly_chart`. With two synthetic clinics and default scales, changing the initial selection preserved both overview bars. The weekly axis changed from a maximum of 100 to 20. Adding `alt.Y("per_100:Q", scale=alt.Scale(domain=[0, 100]))` kept both renderings comparable. Choose a common domain that covers the full release. Fix the calendar range for the same reason.

Figures 9 and 10 of the BeerViz report show how the full dataset overwhelmed an initially legible color scheme. Ask what changes when six clinics become sixty. Keep the overview searchable and the selected clinic labeled. Page 12 describes users expecting a filter to remove items. “Show weekly detail for” tells readers exactly which panel changes. Keep essential labels visible without hover.

[Inline HTML export](https://altair-viz.github.io/user_guide/saving_charts.html) worked with `vl-convert-python` 1.9.0. The rendered states verify filtering and axes. They do not establish browser interaction or validate the original clinic records.

### Close the decision

For a persistence audit, propose the following rule before opening the weekly panels. Choose the clinic with the most observed weeks above 18 per 100. Display missing weeks separately. Put the threshold on all six panels. The figure shows **Juniper** above the line in all 16 weeks and Cedar in the last eight. Bay has a missing week. Even dropping any one Juniper week leaves every remaining point above 18, so their pooled rate must also exceed 18.

If the priority were workload, Harbor has the most cases at 734. Cedar merits a different inquiry into what changed after week 8. The charts cannot identify the cause.

At 135 lines, this lecture has room for the paired selection states and a decision. Keep standardization and funnel plots in [BONUS](../../11/BONUS.md). Clarify that resampling individual appointments independently can miss dependence among repeat visits by one patient.

[Open lecture 11](../../11/lecture_11.md) · [Back to overview](#where-to-start)

</section>
