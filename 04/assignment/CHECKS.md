# Assignment 04 checks

Run all notebook cells to write `case_report.json`. The final cell and `python3 check_assignment.py` check that saved file. The instructor reads the notebook interpretation separately.

| Check | The saved report contains |
| --- | --- |
| `style: word_count` | Exact word counts for `first_half`, `second_half`, and `full` using the notebook's word pattern. |
| `style: mean_word_length` | Mean word lengths for the same three sections, counting internal apostrophes. |
| `style: unique_fraction` | Distinct lowercase words divided by all words in each section. |
| `rankings: closure` | Up to three positive closure matches with their TF-IDF cosine scores, in ranked order. |
| `rankings: work` | Up to three positive work matches with their TF-IDF cosine scores, in ranked order. |
| `rankings: missing` | An empty list for the query with no match. |
| `dates: saved matches and offsets` | Date records for every saved closure hit, with exact text and half-open character offsets in the passage. Passages without written dates have `[]`. |
| `closure evidence: source and quote` | The passage ID among the closure hits and the exact announcement, including its date. |
| `closure evidence: date matches the notice` | The written closure date by itself, matching the announcement. |

JSON indentation, object key order, and extra fields are ignored. Mean word lengths may be rounded to two decimal places. Fractions and scores may be rounded to three.
