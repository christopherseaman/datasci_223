# Assignment 4. The Red-Headed League case report

Iris needs a reading-room exhibit label supported by the actual story. Use the complete frozen reading passage in `red_headed_league.txt`. It contains Arthur Conan Doyle's public-domain story *The Red-Headed League*, from [Project Gutenberg ebook 1661](https://www.gutenberg.org/ebooks/1661). The class copy was extracted from a [pinned mirror](https://raw.githubusercontent.com/RajRudra06/FGAI-Assignment-IA2/b9067c2a9a5b56bc56ba1ababe30dc8322ba6e73/data/sherlock_raw.txt). The notebook verifies the file against its recorded checksum.

1. Run `python -m pip install -r requirements.txt` from this folder in your Python 3.12 environment. Open [BOOK_REPORT.ipynb](BOOK_REPORT.ipynb) and select that environment as the kernel. The notebook checks the local story before loading it.
2. Implement `measure_style` and return the number of words, the mean word length, and the fraction of distinct lowercase words. Report the first half, second half, and full story. Use the word definition given in the notebook.
3. Implement `find_dates` and `rank_passages`. The date function returns the exact text and character offsets of each written date. The ranking function returns at most three positive TF-IDF matches. Inspect the passages returned for the closure query. The report saves each closure hit's date records in `dates`, keyed by passage ID.
4. Record a passage ID, the exact closure notice including its date, and the date by itself. Complete the reading interpretation in the notebook.
5. Run all cells and commit the completed notebook and `case_report.json`. The final cell checks the saved report. You can also run `python3 check_assignment.py` from the assignment folder. See [CHECKS.md](CHECKS.md) for the completion criteria.

The instructor reads your interpretation of the ranking and the differences between the two halves. The automated checks grade the saved case report.
