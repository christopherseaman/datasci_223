# Week 11 demos

Each notebook generates the same fictional appointment roster from its own first cells. Open its Colab link from the lecture, or open the committed notebook in VS Code and select a Python 3.12 Jupyter kernel. Run all cells. The first code cell installs Altair, pandas, and the chart renderer. No API key or external dataset is required.

To regenerate a notebook locally, run `jupytext --to notebook 01_count_rate.md` in this directory, then run `jupyter nbconvert --to notebook --execute --inplace 01_count_rate.ipynb`. Substitute the other notebook stems for Demos 2 and 3. Put the generated PNGs in the lecture media folder when updating the figures.

Demo 3 saves `linked_detail.html` in its working directory. Open that file in a browser to use the clinic selector. In Colab, use the Files pane to download it. The static figure and evidence table accompany the interactive chart.
