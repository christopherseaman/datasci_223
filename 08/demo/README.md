# Lecture 08 demos: LLM applications and workflows

The three demos target Python 3.12. After their dependency install, the default runs use the embedded release and need no external model service. A scripted model stands in for a remote LLM, so traces demonstrate harness behavior without credentials or paid calls.

## Demos

| Demo | Source | Colab | Focus |
| --- | --- | --- | --- |
| 1 | [`01_agents.md`](01_agents.md) | [open](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/08/demo/01_agents.ipynb) | Fixed shipment workflow and reconstructed context |
| 2 | [`02_rag_pipeline.md`](02_rag_pipeline.md) | [open](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/08/demo/02_rag_pipeline.ipynb) | Retrieval, source IDs, and missing evidence |
| 3 | [`03_workflows.md`](03_workflows.md) | [open](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/08/demo/03_workflows.ipynb) | Fixed versus adaptive traces, permissions, and turn limits |

## Local run

```bash
python -m pip install -r requirements.txt
jupyter nbconvert --to notebook --execute 01_agents.ipynb --output /tmp/01_agents.executed.ipynb
```

The Markdown files are the reviewable sources. Run `python3 sync_notebooks.py` after changing `agent_harness.py` or a Markdown source; the script regenerates each notebook and embeds that exact helper source. No API key, Node process, remote database, or mutable download is required.

Demo 3 includes an optional provider-backed comparison. Install `openai-agents`, supply an API key, then set `LIVE` to True to try the same synthetic S-106 case. The notebook displays the returned tool calls and answer. The saved classroom run uses scripted proposals.
