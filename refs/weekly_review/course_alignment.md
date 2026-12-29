# DataSci 223 course alignment and assignment cases

## What 217 supplies

DataSci 217 moves from the shell, VS Code, Git and reproducible Python environments into notebook state, validation, joins, grouped coverage, time windows and charts. Weeks 09–11 have public materials on feature availability, leakage, baselines, frozen evaluation, and forecasting. The first three 223 units can assume students have seen those workflow habits. They introduce their own Polars and SQLite methods from first use. [217 course outline](https://github.com/christopherseaman/datasci_217/blob/main/index.md)

DataSci 217’s handouts tell students which artifact answers each check. Its grading uses a trusted checker with actionable local and Actions results. The staff code records the checker and submission revisions. DataSci 223 uses this model for all eleven pass/fail assignments. Students check their saved results locally or on push. Instructors grade the submitted files with a separate copy of the course checks. [217 grading](https://github.com/christopherseaman/datasci_217/blob/main/README.md) · [217 checker example](https://github.com/christopherseaman/datasci_217/tree/main/03/assignment_checks) · [223 export](../assignment_exports.md)

## How 224 may change future sequencing

This year’s 223 sequence stands on its own. DataSci 224’s Spring 2026 materials develop probability, linear algebra and likelihood before regression, penalties, tree ensembles and PCA. The available Week 7 slides teach dense layers, optimization and backpropagation. Week 8 teaches convolution and transfer. Week 9 moves through encoder and decoder models, attention, and GPT. [224 Week 1](../Datsci224_2026/Week1/Week1.pdf) · [224 Week 7](../Datsci224_2026/Week7/week7.pdf) · [224 Week 8](../Datsci224_2026/Week8/week8.pdf) · [224 Week 9](../Datsci224_2026/Week9/week9.pdf)

With concurrent dates, 223 vision could follow neural networks and precede transformers. Students would use convolution and transfer together, then study retrieval, prompting and agent workflows consecutively. Keep the 223 explanations self-contained unless the concurrent lesson has a known earlier date. Classification in 223 focuses on review workload, evidence and decisions. That gives students a different problem from deriving a model in 224.

## What the SQL mystery gets right

A recognizable question makes the first action obvious. Each clue names the person, table, or condition to investigate next. Students choose their own SQL route through the case. The final submission checks whether they identified the culprit. Other assignments can use intermediate checks when they help students judge which result to trust. [SQL mystery](../../03/assignment/README.md) · [Teaching material by topic](../Materials/README.md)

## 01 · Debugging and reproducibility

The first break checks whether two kernels see the same 50-by-7 intake. The second compares a 500 kg row’s plausible-looking calculation with missing-column and bounds rejections. The third traces the string-age error and recovers 10 eligible rows. These skills follow 217’s notebook, data-contract and traceback work. The old queue grader accepted an omitted eligible patient and a duplicate because total size and the three highest scores stayed fixed. The assignment now replays the complete queue against both intakes and verifies every ID and score. [Lecture](../../01/lecture_01.md) · [Assignment](../../01/assignment/README.md) · [Detailed review](01.md)

## 02 · Polars and pipelines

The scan retains 58,865 segments after filtering. Of those, 137 early-morning segments belong to a bedtime before the reporting window. The second break uses that discrepancy to test the grouping rule. Calendar dates suggest 1,043 matched diary nights. Correct bedtime dates yield 988 matches from the same 1,050 eligible nights. The release audit distinguishes 62 sensor gaps from 46 sensor nights with missing diary efficiency. The EHR assignment checks the site-level evidence, then the report, then the site recommendation. The most cases occur at SITE-002. SITE-005 has the largest fraction, with 815 of 2,161 patients. [Lecture](../../02/lecture_02.md) · [Assignment](../../02/assignment/README.md) · [Detailed review](02.md)

## 03 · SQL and evidence joins

The catalog break establishes 412 invoices and $2,328.60. The join break reconciles 2,240 sale lines to the same total. The final break compares top genres within markets and keeps Argentina’s two tied leaders. These checks extend the roster and key discipline taught in 217 and the preceding Polars unit. A Chinook query demonstrates how one result narrows the next query. In the original mystery, students choose their own route through the clues and use the solution cell to check their suspect. [Lecture](../../03/lecture_03.md) · [Assignment](../../03/assignment/README.md) · [Detailed review](03.md)

## 04 · Text processing and retrieval

The first break preserves “no” in a negation example. The second connects the year 1888 to Watson’s journey by its paragraph and offsets. The third finds that the top photograph hit only mentions the photograph, while the second gives its hiding place. Week 07 builds on that distinction between search rank and evidence. The five-check assignment accepted a date function that missed October 19, 1890. Its fixture examples both use single-digit days. The extraction demo also promises dates and places but demonstrates years. A case about whether Wilson quit or the League closed could require a supporting passage, the exact date span, and one rejected high-ranking hit. [Lecture](../../04/lecture_04.md) · [Assignment](../../04/assignment/README.md)

## 05 · Classification and review queues

The footwear score exercise shows how a higher cutoff raises missed boots from five to nine. The biopsy exercise chooses the forest at 0.50 under a 45-case validation budget. A similar 217 exercise fills 38 slots per batch by rank, which produces a different policy. The final break follows two boots incorrectly sent to the sneaker bin and preserves 220 held-out rows. All six assignment checks passed when a notebook selected logistic regression but used forest scores in its test submission. They also passed when a shoe photo stood in for the confusion plot. A conveyor case could ask students to reconcile a sealed second queue to its frozen rule and trace one image ID to its origin. [Lecture](../../05/lecture_05.md) · [Assignment](../../05/assignment/README.md) · [217 review queue](https://github.com/christopherseaman/datasci_217/blob/main/10/demo/demo3_trees_boosting_networks.md)

## 06 · Neural networks

The boundary demo contrasts 88% and 99% validation accuracy on moons. The Dense demo keeps the epoch selected by validation loss. The CNN comparison evaluates the same 360 test images, with 339 correct for Dense and 343 for the CNN. In the 8-as-1 confusion, four example IDs fail both models, two are corrected, and one becomes a new error. A scanner case could ask whether an update fixes the suspected stroke pattern. Six assignment checks test numeric outputs and reported counts. Two unrelated but nonblank charts still passed. The Dense demo now caps Keras below 3.16. Keras 3.15.1 saved and reloaded the selected model in the TensorFlow 2.16.1 and NumPy 1.26.4 environment. [Lecture](../../06/lecture_06.md) · [Assignment](../../06/assignment/README.md) · [Detailed review](06.md)

## 07 · Language models and prompting

The first break varies a token distribution with temperature. In the second, a high semantic score can still return the wrong ticket. The third distinguishes recovering JSON from matching the evidence sentence. That order gives the Week 08 harness a clear purpose. The ten assignment checks passed squared cosine scores and blank checkpoint responses. A harmless notebook magic also failed because the grader executes cell text as ordinary Python. A case about recovering a missing item could follow a candidate ticket from ranking through exact-quote verification, with an irrelevant high scorer to rule out. [Lecture](../../07/lecture_07.md) · [Assignment](../../07/assignment/README.md)

## 08 · Agents and workflows

The fixed review establishes the expected shipment decision. The second break follows the named lookup result into the model’s next request and compares an unknown shipment with a missing policy. The third shows that changing only the policy maximum can change the decision, and that a mismatched policy stops the run. The local reference passed 23 checks. A completion that omitted logger validation passed too and incorrectly released a cold shipment with an unreadable logger. A transfer case can use a dispatch note quoting one policy and an authoritative shipment record naming a different version. Its trace must establish which rule applies and when a missing field prevents release. [Lecture](../../08/lecture_08.md) · [Assignment](../../08/assignment/README.md)

## 09 · Vision and transfer

The input demo shows why a rotation can change a digit’s label. The feature demo compares 72/73 correct for pixels with 71/73 for frozen features on the same validation IDs. The review budget chooses 0.85, yielding 63 of 73 accepted with zero accepted errors on test. The assignment repeats this on other digits and passed seven checks. An insertion-order solution passed but selected the wrong head when tied features appeared first. A card investigation could follow one record through an altered image, both representations, the selected validation rule, and the new batch’s queue. [Lecture](../../09/lecture_09.md) · [Assignment](../../09/assignment/README.md)

## 10 · Experimentation

Balanced interface order shows a smaller timing difference than putting the illustrated version second. The roster break finds 163 open follow-up windows. The mature comparison estimates +6 points with a 95% interval from +0.9 to +11, crossing the worthwhile +3 target. The assignment already has a natural case: reconstruct the observable participant records and decide whether Maya can defend a release. Its fifteen checks rejected premature outcome filling but accepted a plot without the +3 line. Inspect the plotted marks as well as the numeric report. [Lecture](../../10/lecture_10.md) · [Assignment](../../10/assignment/README.md)

## 11 · Visualization

The first break distinguishes Harbor’s 734 cases from Juniper’s 223/823 rate. The second distinguishes Cedar’s persistent change, Bay’s missing week, and Juniper’s sparse 2/8 example. The third uses a linked chart to retrieve underlying evidence while the overview stays fixed. The bookmobile assignment transfers these decisions and passed six checks. It rejected an unweighted mean of weekly rates but passed panels with swapped route headings because the tooltips still identified the routes. One audit slot gives Elena a reason to name a clinic and particular week and cite both numerator and denominator. [Lecture](../../11/lecture_11.md) · [Assignment](../../11/assignment/README.md)
