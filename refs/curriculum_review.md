# DataSci 223 curriculum review

The weekly reviews describe the teaching order, three demo breaks, and previous assignment tests. For current grading, use the [instructor guide](assignment_exports.md). All eleven assignments use the DataSci 217 workflow. The course checker reads saved results without running submitted notebooks or scripts. The final project has a separate brief and no assigned dataset.

[Course alignment with 217 and 224, plus the case for each assignment](weekly_review/course_alignment.md) · [Materials by lecture topic](Materials/README.md)

## Adversarial review

The tables below record tests of earlier revisions, including the former notebook execution checks. Their test counts and requirements apply to those revisions. The exported handout’s `CHECKS.md` gives the current criteria.

| Week | What the check exposed | What changed |
| --- | --- | --- |
| [01 · Debugging](weekly_review/01.md) | Missing log messages and a dropped patient passed. A syntax error counted as validation. | The grader reads actual logs, tests bad inputs in isolation, and checks all four BMI results. |
| [02 · Polars](weekly_review/02.md) | An inner join dropped zero-case sites and passed on generated data. | The grader reruns the notebook on a small input with zero cases, duplicate diagnoses, and cutoff boundaries. |
| [03 · SQL](weekly_review/03.md) | A blank notebook passed with previously saved SQL evidence. | Grading reruns the submission in scratch and checks the saved evidence against its output. |
| [04 · NLP](weekly_review/04.md) | A harmless notebook magic failed. Quoting the entire passage passed the evidence check. | Grading uses a notebook kernel and requires the specific closure sentence. |
| [05 · Classification](weekly_review/05.md) | The demo review budget eliminated no candidates. A blank error plot passed. | The budget now changes eligibility, the gallery shows both errors in its selected pair, and the checker rejects a blank plot. |
| [06 · Neural networks](weekly_review/06.md) | Dense mistakes masked some CNN mistakes in the same gallery. Duplicate CSV field names passed. | The demo counts each model independently. The grader rejects ambiguous prediction columns. |
| [07 · Transformers and prompting](weekly_review/07.md) | An embedded fragment counted as an exact sentence. Dropping positive search hits went undetected. | Sentence boundaries and complete ranked hit lists are exercised on fresh inputs. |
| [08 · Agents and workflows](weekly_review/08.md) | A tool could return a row for the wrong shipment. Demo 2 skipped the promised next model input. | The harness verifies source identity. Students inspect named tool messages in the next request. |
| [09 · Computer vision](weekly_review/09.md) | A NumPy integer broke JSON output. The wrong cutoff won a tie and still passed. | Output accepts valid NumPy counts, and held-out fixtures exercise the threshold tiebreaks. |
| [10 · Experiments](weekly_review/10.md) | CSV inference merged `0001` and `1`. Wrong window boundaries and a missing decision branch passed. | The starter preserves IDs and normalizes offsets. Fixtures distinguish all decision branches and exact cutoff behavior. |
| [11 · Visualization](weekly_review/11.md) | Averaging weekly rates passed. A valid ordinal axis failed. | A new fixture reverses the ranking if denominators are mishandled. The grader checks plotted weeks and actual tooltips. |

## Lecture-by-lecture review

| Week and detailed review | What the lecture and demos build toward | What the assignment check distinguishes |
| --- | --- | --- |
| [01 · Debugging](weekly_review/01.md) | Reproduce the intake, catch malformed input at the boundary and inspect a failing calculation in VS Code. | The configured threshold changes the count. The earlier grader required the strict comparison and passes a correct completion on 13 checks. |
| [02 · Polars](weekly_review/02.md) | Filter a scan, keep eligible nights with missing sensor readings, then export a configured report. The two readings on either side of midnight belong to one bedtime date. | The 25,000-patient assignment counts distinct patients within site. Moving cases between sites while preserving the grand total failed. |
| [03 · SQL](weekly_review/03.md) | Follow 412 invoices into 2,240 sale lines. Revenue must still sum to $2,328.60 before ranking genres within markets. Retain tied leaders. | Two different sets of mystery queries passed. A submission named the right suspect but returned 1,228 crime reports for a one-report clue and failed. |
| [04 · NLP](weekly_review/04.md) | Preserve meaningful tokens, extract dates in context and rank passages in a complete Sherlock Holmes story. Search leads a reader to evidence. | A different whole story tests transfer. A genuine sentence from the correct passage still failed when it did not support the reported finding. |
| [05 · Classification](weekly_review/05.md) | Fit on training data, use validation to set a review threshold, freeze it, then inspect individual held-out errors. | The Fashion-MNIST reference flagged 141 test images, including 131 sneakers. Reversing test decisions while retaining the scores failed. |
| [06 · Neural networks](weekly_review/06.md) | Start with probabilities and loss. Compare a Dense classifier and a CNN on the same handwritten images and inspect the mistakes. | Two completions passed with different winning models. A notebook carrying previously valid artifacts without recreating them failed. |
| [07 · Transformers and prompting](weekly_review/07.md) | Move from probabilities over fixed classes to next tokens. Compare text retrieval methods, assemble a request with examples and sources, and check the resulting extraction. | The Moon Scoop case file requires ranked source IDs and evidence for each extracted item. A validator that accepted an irrelevant verbatim quote failed. |
| [08 · Agents and workflows](weekly_review/08.md) | Inspect which records, instructions and tools appear in a request, then compare a fixed sequence with a model proposing its next lookup. Read the evidence and stop reason for each case. | The starter has a decision to implement. The checker replays it on changed shipments and policies. A fixed policy, missing trace and fabricated trace each failed. |
| [09 · Computer vision](weekly_review/09.md) | Return to image representations. Compare scaled pixels with hidden features learned on separate source digits, then freeze a confidence threshold against a human-review budget. | A different fixture makes frozen features win at 0.95. Hardcoding the original winner or rejecting examples exactly on the threshold failed. |
| [10 · A/B testing and research design](weekly_review/10.md) | Choose a design and paired or independent comparison, audit a randomized roster at two cutoffs, and compare the effect interval with a worthwhile gain. | An early release has 190 open windows. Treating pending outcomes as zeros or recycling timing results from a different pilot failed. |
| [11 · More data visualization techniques](weekly_review/11.md) | Compare counts with rates, show coverage and uncertainty in small multiples, then link the ranking to weekly evidence with a keyboard-accessible selection. | The separate bookmobile assignment accepts two chart implementations. Connecting observations across a missing week or making the marks invisible failed the rendered chart checks. |

## What students bring from 217

| Precursor material | Where 223 uses it |
| --- | --- |
| Weeks 01–03 introduce the shell, Git, VS Code, Python and arrays. Week 04 adds notebooks and tabular data. | Week 01 starts at a reproducible failure. Week 05 can show a row of features and a score, while Week 06 still explains the network operations that produce the score. |
| Weeks 05–06 cover data cleaning, keys, cardinality and reshaping. Weeks 07–09 cover chart encodings, grouped summaries, time windows and missing readings. | The Polars and SQL units teach what changes when the row or join key changes. Later, the same distinction separates a missing confirmation from incomplete follow-up and preserves a gap in a chart. |
| The public Week 10 materials cover inference, baselines, validation and leakage. Week 11 works through a forecast from a stated question to a checked result. | Week 05 works through model selection before using it. Week 10 introduces study design, sampling uncertainty, and the effect estimate on its own. The visualization assignment uses a supplied release. |

## Decisions across the machine learning sequence

- **04 → 07.** A paragraph ID, a shared query/document vocabulary, cosine similarity and a quote give students a baseline for learned embeddings and generated answers. Students can ask whether retrieval failed or whether the answer misused a relevant passage.
- **05 → 06 → 09.** Week 05 separates a score from a decision and freezes the rule before testing. Week 06 changes the representation while keeping the images and evaluation split fixed. Week 09 changes what is transferred and measures workload as well as errors.
- **06 → 07 → 08.** A probability distribution over ten labels becomes a distribution over tokens. Examples, source text, role-tagged messages and output constraints shape a single request. A harness constructs the next request from allowed tools and observed results. The agent assignment tests how that decision changes with new evidence.
- **10 → 11.** A raw total can reflect exposure or workload. After inspecting trial denominators, students can decide which comparison warrants a site audit. Demonstration clinics and assignment bookmobile routes give the visualization unit its own purpose.

## Teaching and distribution

The course retains the 223 Markdown lecture, three numbered demo breaks, Python 3.12 and weekly pass/fail assignments. The 217 materials informed the standalone notebook setup, stakeholder questions, staged decisions and isolated student export. The optional reference sections hold material such as Parquet layout, sequence models and sequential inference. The active 217 and 223 weeks were checked for reused XKCD artwork, including BONUS and notebook Markdown.

Use the local exporter before creating a student template. It copies the named inputs and grader, clears saved notebook answers and omits instructor solutions. Each weekly review distinguishes local execution evidence from hosted services. [Instructor export guide](assignment_exports.md) · [Open final project](../project.md)
