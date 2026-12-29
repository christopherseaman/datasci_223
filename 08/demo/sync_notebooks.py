"""Regenerate notebooks and embed the exact authoritative helper source."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
names = ["01_agents", "02_rag_pipeline", "03_workflows"]
subprocess.run(["uv", "run", "--with", "jupytext", "jupytext", "--to", "notebook", *[f"{name}.md" for name in names]], cwd=ROOT, check=True)
source = (ROOT / "agent_harness.py").read_text()
code = "#@title Load the local teaching harness\nimport sys, types\nagent_harness = types.ModuleType('agent_harness')\nexec(" + repr(source) + ", agent_harness.__dict__)\nsys.modules['agent_harness'] = agent_harness\n"
for name in names:
    path = ROOT / f"{name}.ipynb"
    notebook = json.loads(path.read_text())
    cell = {
        "id": "local-shipment-harness",
        "cell_type": "code",
        "execution_count": None,
        "metadata": {"tags": ["authoritative-harness-source", "hide-input"], "collapsed": True},
        "outputs": [],
        "source": [code],
    }
    title = next(index for index, item in enumerate(notebook["cells"]) if item.get("cell_type") == "markdown" and "# Demo" in "".join(item.get("source", [])))
    setup_note = {
        "id": "local-shipment-harness-note",
        "cell_type": "markdown",
        "metadata": {"tags": ["authoritative-harness-note"]},
        "source": ["### Reproducible offline setup\n\nThe next collapsed cell embeds the exact source from `agent_harness.py`; rerun `sync_notebooks.py` after changing that source. The case records and policies are embedded in the notebook.\n"],
    }
    notebook["cells"].insert(title + 2, setup_note)
    notebook["cells"].insert(title + 3, cell)
    path.write_text(json.dumps(notebook, indent=1) + "\n")
