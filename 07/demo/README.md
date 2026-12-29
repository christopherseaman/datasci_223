# Week 07 demos

Run each notebook from its first cell. The setup cell installs its Python dependencies. The default path needs no API key.

| Demo | Local notebook | What the notebook uses |
| :--- | :--- | :--- |
| 1 | [Tiny text generation](01_microgpt.ipynb) | Shipped names and checkpoint, fetched from the course repository if absent |
| 2 | [Retrieve support tickets](02_embeddings_finetuning.ipynb) | Fictional tickets defined in the notebook, scikit-learn, and matplotlib |
| 3 | [Audit extraction prompts](03_api_prompt_engineering.ipynb) | Recorded model replies and fictional practice responses |

For a local run, open the notebook in VS Code with a Python 3.12 Jupyter kernel. Demo 3 also has an optional API path. Leave LIVE set to False for classroom replay.

To rebuild the notebooks after editing the Markdown sources, run:

```bash
uv run --with jupytext jupytext --to notebook 0*.md
```
