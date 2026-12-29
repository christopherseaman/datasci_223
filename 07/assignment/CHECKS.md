# Assignment 07 checks

Run all notebook cells to write `output/case_file.json`. The final cell and `python3 check_assignment.py` check that saved file against the supplied ticket and reply fixtures. Add your written answers under **Look at the case file**.

| Check | The saved case file contains |
| --- | --- |
| `search: Q01` | The positive freezer-key matches with their TF-IDF cosine scores, in ranked order. |
| `search: Q02` | The positive strawberry-badge matches with their TF-IDF cosine scores, in ranked order. |
| `search: Q03` | An empty list for the satellite query. |
| `review: one outcome per source` | Exactly one record for each of the eight ticket IDs. |
| `review: supported items and quotes` | Accepted items paired with their exact source sentences. |
| `review: M03 abstention` | `abstain` with null item and quote. |
| `review: M04 needs review` | `review` with null item and quote for the item and quote mismatch. |
| `review: M06 needs review` | `review` with null item and quote for the unreadable reply. |
| `review: M07 needs review` | `review` with null item and quote for the mismatched source. |
| `review: M08 needs review` | `review` with null item and quote for the unsupported item. |

JSON indentation, object key order, review record order, and extra fields are ignored. Scores may be rounded to three decimal places.
