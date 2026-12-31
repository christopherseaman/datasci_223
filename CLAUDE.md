# AGENTS

Applied Data Science with Python course materials (UCSF DataSci 223, Spring 2025). Documentation-heavy repo for beginners; lectures are long-form Markdown with demos. Adapt/update previous year's content from `refs/lectures_25/` when possible.

**Course structure**: Applied survey course—each week covers a single topic, either standalone (e.g., SQL) or as part of a series building complexity (classification → neural networks → LLMs → LLM API/agentic/workflows).

**GitHub Pages site URL**: `https://christopherseaman.github.io/datasci_223/` (deployed via Eleventy; images use relative paths from the referring document, e.g., `media/xkcd_selection_bias.png` from `03/lecture_03.md`)

**IDE**: VS Code is the common IDE for this class.

**Audience**: Health data science masters students who are beginners in programming (Python, git, shell commands).

## Source of truth

- `CLAUDE.md` (aliased as `AGENTS.md`) is the source of truth for agent work in this repo.

## Repository layout

- `XX/`: Current year's lecture directories (01–11), each containing `lecture_XX.md`, `media/`, `demo/`, `assignment/`. The separate open-ended final project lives in `project.md`.
- `_includes/`: Eleventy templates and inline CSS (`layout.njk`, `sidebar.njk`).
- `_data/nav.js`: Site navigation structure (lectures, links, tracks).
- `.eleventy.js`: Eleventy build config (passthrough copy, computed titles/permalinks, collections).
- `package.json`: Node dependencies (Eleventy, syntax highlighting, markdown-it plugins).
- `refs/`: Reference material — prior year lectures (`refs/lectures_24/`, `refs/lectures_25/`), data links, PhysioNet notes, SQL guide, debugging tips, etc.
- `scripts/`: Utilities (e.g., `fetch_xkcd_2x.py` for downloading XKCD comics).
- `refs/all_xkcd.csv`: Historical XKCD titles and filename aliases.

## Build and preview

- **Site (Eleventy)**: Node.js 24+. `npm install`, then `npm start` for local preview or `npm run build` for static output to `_site/`.
- **Demos/assignments (Python)**: Python 3.12. **Prefer `uv`** for local dev (`uv venv .venv && uv pip install -r requirements.txt`); student default is `python -m venv`.
- Deploy: CI auto-deploys on push to main via `.github/workflows/deploy.yml` (Eleventy build + GitHub Pages artifact).

## Authoring workflow

- **Heading hierarchy**: Each lecture has a single `# Title` (rendered as `<h1>`), with content sections using `##` and subsections using `###`/`####`.

### Lecture style (student-facing)

- **Primary goal**: students should be able to read/scan the lecture and understand concepts on first exposure.
- **Beginner-friendly**: avoid jargon; define terms when introduced. Build knowledge incrementally.
- Explain ideas with diagrams, screenshots, worked tables, and actual outputs throughout the lecture. Put the visual beside the explanation it supports.
- Lectures explain methods, why they matter, best practices and common mistakes. Give the result and explain the cause beside each short example.
- Write clear, dense, informal prose with room for a good joke. Keep lectures free of vignettes, narration and questions for the room. Stakeholder requests and runnable investigations belong in demos. Speaking prompts belong in `NOTES.md`.
- Spread relevant comics and visual jokes across each block. Keep them visible beside the concepts they illustrate. Use each xkcd comic once across DataSci 223 and 217.
- Order topics by what students need to understand. For example, a classifier can rank cases before anyone chooses a threshold. Moving the threshold then shows why catching more cases can also produce more false alarms. Group alternative methods around the question they answer. Choose the clearest example for each concept, even when that changes the dataset, story, or code.
- Teach daily methods and required assignment concepts in the main lecture. Put specialized alternatives and advanced theory in the lecture’s `BONUS.md`.
- **No time estimates**: do not include time cues/estimates for sections, demos, or assignments.

### Lecture formatting

- Title is a single `# Title` heading; main sections use `##`, subsections `###`/`####` (never bolded fake headings).
- Prefer concise bullets over long prose with 4-space indents for nesting.
- Each major section should usually include:
  - a short explanation of the method and when to use it, adapted from prior lectures where useful (`refs/lectures_25/` and `refs/lectures_24/`)
  - a diagram, worked table, or actual output that explains the concept
  - a `### Reference Card: ...` table
  - a short `### Code Snippet: ...`
- Place visuals before code.
- Mark demo breaks only with `## LIVE DEMO!`, `## LIVE DEMO!!`, `## LIVE DEMO!!!` (first/second/third demo). Link the runnable Colab notebooks directly under their marker. Link the local guide for terminal or IDE walkthroughs in `XX/demo/`.
- Skip "Summary" sections.

### Reference card formats

Two standard formats for reference cards:

**Multi-method reference table** — for related methods that don't need dedicated subsections:

```markdown
### Reference Card: spaCy Basics

| Category | Method / Attribute | Purpose & Arguments | Typical Output |
| :--- | :--- | :--- | :--- |
| **Setup** | `spacy.load("model_name")` | Loads a language pipeline (e.g., `"en_core_web_sm"`). | Language object (`nlp`) |
| **Process** | `nlp("Text string")` | Processes text through the pipeline. | `Doc` object |
| **Tokenization** | `[token.text for token in doc]` | Breaks `Doc` into individual words/punctuation. | `List[str]` |
| **Linguistic** | `token.pos_` | Returns the Part-of-Speech tag (e.g., NOUN, VERB). | `String` |
| **Entities** | `doc.ents` | Accesses named entities found in the text. | `Span` objects |
```

**Single-function deep-dive** — for complex functions needing detailed documentation:

```markdown
### Reference Card: `spacy.load()`

| Component | Details |
| :--- | :--- |
| **Signature** | `spacy.load(name, *, vocab=True, disable=[], exclude=[], config={})` |
| **Purpose** | Loads a trained pipeline package by name and returns a `Language` object. |
| **Parameters** | • **name** (str): The package name or path to data directory.<br>• **disable** (list): Names of pipeline components to ignore (e.g., `['tagger', 'parser']`).<br>• **exclude** (list): Pipeline components to skip entirely and never load.<br>• **config** (dict): Overrides for model configuration. |
| **Returns** | `Language`: A stateful container that processes text and returns `Doc` objects. |
```

### Assets and links

- Assets live alongside their lecture folder (e.g., `01/media/...`).
- Images use relative paths from the referring document (e.g., `media/xkcd_selection_bias.png` from `03/lecture_03.md`), NOT absolute paths.
- XKCD helper: shark-repellent's `xkcd.py` (`X=https://raw.githubusercontent.com/christopherseaman/shark-repellent/main/xkcd/xkcd.py`). `uv run "$X" index` refreshes its cache from the [XKCD JSON API](https://xkcd.com/json.html). `uv run "$X" used --root . --root ../datasci_217` shows references in both repositories. `uv run "$X" search merge database --root . --root ../datasci_217 --exclude-used` chooses candidates conservatively, including references in archived material. Confirm the ID, title, and artwork against both courses’ active lectures, bonus readings, and demos. Check legacy filenames against `refs/all_xkcd.csv` and reuse a suitable local copy. `uv run "$X" fetch 1597 --outdir 02/media` saves `xkcd_1597.png`. Use the numbered filename for new downloads.

### Notes

- Place speaking notes in `NOTES.md` with matching headings after the lecture text is complete.
- Notes should contain the actual things to say — short talking points, anecdotes, clarifications, common mistakes to call out — not instructions like "talk about X" or restatements of what's already in the lecture.
- No inline HTML comment speaking notes in the lecture text.

## Demo structure and conventions

Lectures include 3 hands-on demos at ~1/3, ~2/3, and end of 90-minute session. Demos build on lecture content with realistic complexity.

**Content philosophy:**

- **Lecture code blocks:** Short, simple, minimal examples demonstrating single concepts
- Open analyst demos with a concrete ask from a named stakeholder. Use realistic health data and edge cases that affect a decision.
- Build from the concepts taught before the break. Use short bullets for decisions students must make. Show the table, plot, or check that informs the next meaningful step.
- Keep the route short enough to redo alone. Give students setup, expected results, and a clear completion checkpoint.

**File naming convention:** `0Xy_description.suffix`

- `X` = demo number (1, 2, 3)
- `y` = order within demo (a, b, c, ...; omit if single file)
- `description` = very short descriptor (1-3 words)
- `suffix` = file type (`.md`, `.py`, `.ipynb`, `.yaml`, etc.)

**Markdown → Jupyter conversion:**

- Follow DataSci 217’s notebook examples in `../datasci_217` for best effort Colab compatibility. Each notebook installs its dependencies and obtains the inputs it needs in a fresh runtime. Give local run instructions for the same notebook and use terminal or IDE walkthroughs when those tools are the subject.
- Write notebook demos as `.md` files (easier to review, git-friendly)
- Convert with `jupytext --to notebook demo/*.md` before class
- Use jupytext percent format (`#%%`) or markdown format for cells

## Assignment structure

Weekly assignments are **pass/fail** and should be straightforward for students who understand the lecture content. Use the DataSci 217 grading workflow. Students run `python3 check_assignment.py` in their exported handout. GitHub Actions gives feedback on push. Instructors run the course copy of the checks against submitted artifacts.

- Ask students to repeat the decisions taught in lecture and demo independently. Use the end-to-end demo as a template for the weekly task. Students choose the question, data, and methods for their separate final project.
- When eligibility depends on who was enrolled at a cutoff, start from that roster. Keep eligible patients with missing readings. Use records and labels available by each decision cutoff. In predictive workflows, audit release coverage on the full source. Use training rows for exploratory analysis that informs modeling.
- Each handout has a `CHECKS.md` describing the saved files and successful results. A notebook ends with `from check_assignment import run_checks` and `result = run_checks()`.
- `assignments.json` lists the weekly handout sources. `NN/assignment_checks/_value_checks.py` defines `run_checks(submission_dir)`, returning a stable list of (check name, error message or None) pairs. The common launcher in `scripts/check_assignment.py` reports every check and supports `--json` and `--local-checks`.
- Use `scripts/export_assignment.py` to assemble the student repository. It bundles the same rules and reference files used by the course, a regular copy of the launcher, and the push workflow. Keep solutions and instructor tests outside exports. The original SQL mystery stays intact. Its separate grading instructions ship at export.
- The instructor runs `uv run scripts/grade_submissions.py 02 --local /path/to/student` or supplies `--fork owner/repo`. For automatic fork discovery, supply the confirmed repository in the corresponding manifest entry. Keep grades and rosters private.

### Assignment testing philosophy

- Grade saved artifacts only. Never run student code, import submitted modules, inspect source patterns or use a submitted checker for instructor grading.
- Accept equivalent results, column order and reasonable formatting differences. Compare later files with the student's earlier results to avoid counting the same mistake twice.
- Give a specific fix for each error. Group repeated missing file messages. Keep reports pass/fail. Each check contributes one unit of feedback.
- Use trusted local solutions to verify that the notebook or script produces the requested artifacts. Separate behavioral tests may run instructor code during development.

## Validation protocol (agent checklist)

Do not declare work complete without validation.

For a curriculum revision, read the precursor's delivered material and the neighboring 223 lectures first. Update each lecture in teaching order. Then run each demo on its own and compare the decisions it requires with the text before its break. Finally, complete the assignment from a fresh student copy, run the student and instructor checkers locally, and try a plausible wrong result that both should reject. Report the observed outcomes.

### Lecture ↔ demo alignment

- `XX/lecture_XX.md` includes exactly three break markers: `## LIVE DEMO!`, `## LIVE DEMO!!`, `## LIVE DEMO!!!`.
- Read the lecture outline with the example names removed. What idea does each topic use, extend, or call into question? Move or recast sections whose only connection is a shared example.
- Each break marker links to a standalone Colab notebook or local walkthrough in `XX/demo/`. Each demo practices the concepts taught before its break.
- Lecture does not embed full demo walkthrough steps (those live in `XX/demo/`).

### Demo correctness (including intentional failures)

- Demos run end-to-end without errors unless an error is explicitly introduced for pedagogy.
- For intentionally buggy demos:
  - document the expected failure mode clearly in the demo guide/walkthrough (what error, where it happens, what students should learn)
  - keep the "buggy" artifact and the "fixed" artifact side-by-side (e.g., `02a_*.md` and `02b_*.md`).

**Minimum validation for a demo change:**

- If a demo includes a `.py` script: run it.
- Convert notebook sources as needed and execute each `.ipynb` locally with `jupyter nbconvert --execute`.
- Colab verification is always out of scope. Do not list it as an outstanding check.

### Assignment alignment and completability

- `XX/assignment/README.md` is solvable using only lecture content + demos.
- Assignment prompts match autograder expectations (required artifacts, behaviors, fixed strings if any).

### Scratch completion test

Export to a fresh directory with `python3 scripts/export_assignment.py 02 "$scratch/handout"`. Install the handout dependencies there. Check the starter, a working completion, an equivalent alternative, and a plausible incorrect artifact.

Compare `python3 check_assignment.py --local-checks --json` from the export with `python3 02/assignment_checks/check_assignment.py "$scratch/handout" --local-checks --json` from the course root. An incomplete submission returns status 1 with an informative JSON report. A checker crash is a grading error.

### When to run the Eleventy build

- Do not run `npx @11ty/eleventy` as routine validation.
- Run it only when changing Eleventy configuration, templates, or site navigation (`.eleventy.js`, `_includes/`, `_data/nav.js`).

## Engineering guardrails (per ~/.claude/CLAUDE.md)

- Configuration-first: do not hardcode values that belong in config; prefer centralized settings and utility modules over duplication.
- DRY and separation of concerns: extract shared logic into helpers; keep orchestration separate from business logic and from data/visual layers.
- Simplicity and clear data flow: favor explicit, minimal abstractions with named inputs/outputs; avoid hidden side effects.
- Naming and comments: descriptive function/variable names; brief contextual comments only when logic is non-obvious.
- **Testing/validation required**: never declare work done without actually running the code AND validating output. Run the lecture/demo/assignment validation appropriate to what changed (see "Validation protocol (agent checklist)" above). If testing is impossible, document assumptions and provide user-run verification steps.
- Environment discipline: prefer `uv` for speed, fallback to venv/conda; stable working dir, relative paths; avoid complex one-liners—script it instead.
- Git hygiene: direct, professional commit messages—no cute co-author tags (e.g., "Co-Authored-By: Claude"), no emoji, no "Generated with" footers. Conventional commits preferred.
