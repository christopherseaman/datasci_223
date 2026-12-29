# Assignment 7. The Moon Scoop case file

Mina needs a list of support tickets to read before replacing missing items at the teaching clinic's ice cream social. Use eight fictional tickets and the supplied model-response practice fixtures. No key, model download, or training is required.

1. Open [assignment.ipynb](assignment.ipynb) inside this folder. Its first cell installs the dependencies.
2. Implement `rank_tickets` using Demo 2's TF-IDF and cosine search. Return up to `k` positive results per query, sorted by descending score and then by source ID. The satellite query should have no hits.
3. Implement `review_reply` using Demo 3's parsing and evidence checks. The provided reply must name the matching source ID. Accept an item only if the quote matches the whole source sentence “The [item] is missing.” The supplied notes use periods as sentence separators. Return `abstain` when both fields are null. Return `review` for malformed replies, mismatched IDs, bad types, mismatched quotes, and unsupported items. Review and abstention leave item and quote null.
4. Run all cells and commit `output/case_file.json` with the completed notebook. Submit the three checkpoint answers under **Look at the case file**.
5. The final notebook cell checks the saved case file. You can also run `python3 check_assignment.py` from the assignment folder. See [CHECKS.md](CHECKS.md) for the completion criteria.

The program records three query IDs in `search`, each with a list of `source_id` and `score` records. It records eight outcomes in `review`, each with `source_id`, `status`, `item`, and `quote`. Run the assignment from a notebook kernel whose working directory contains `tickets.json`.

The optional name-generation experiment uses Demo 1's checkpoint. It has no grading checks.
