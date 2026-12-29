---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.17.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Demo 3. Audit two extraction prompts

Mina reviews requests for the training clinic. She wants an item and a source quote for each request. Start by inspecting two recorded API replies, then practice the extraction contract on fictional tickets.

```python
%pip install -q matplotlib openai
```

## Read an actual prompt comparison

The [archived notebook](https://github.com/christopherseaman/datasci_223/blob/cb57dc999520373c63f206d9b80152dc0a69b8e8/07/demo/03_api_prompt_engineering.ipynb) used five public case reports and GPT-4o mini through OpenRouter for both arms. The two raw replies below are from the first of those cases. The prompts differed in both examples and wording. The archived parser could recover JSON from code fences or surrounding prose. The recorded counts cover format alone.

```python
import json
import matplotlib.pyplot as plt

recorded_replies = {'Schema prompt': '{\n  "diagnosis": "periprosthetic infection",\n  "key_findings": ["82-year-old male", "history of cemented THA in 2016", "revision surgery with two-stage strategy", "remaining cement distally", "high age and several comorbidities", "partial weight bearing post-surgery"],\n  "treatment": "revision surgery with explanation and spacer implantation, combined with antimicrobial therapy",\n  "outcome": "not stated"\n}\n', 'Few-shot JSON': '{\n  "diagnosis": "Periprosthetic infection following total hip arthroplasty (THA)",\n  "key_findings": [\n    "History of cemented THA in 2016",\n    "Revision surgery with two-stage strategy",\n    "Intraoperative challenges with remaining cement"\n  ],\n  "treatment": "Revision surgery with cementless short stem and cemented revision cup, combined with antimicrobial therapy",\n  "outcome": "Partial weight bearing allowed post-surgery"\n}\n'}
for label, raw in recorded_replies.items():
    reply = json.loads(raw)
    print(label, reply["diagnosis"], reply["treatment"], sep=" | ")

fig, ax = plt.subplots(figsize=(6, 3))
ax.bar(["Schema", "Few-shot"], [5, 5], color="steelblue", label="JSON recovered")
ax.bar(["Schema", "Few-shot"], [5, 4], color="darkorange", width=0.42, label="All requested keys")
ax.set(ylabel="Recorded case count", ylim=(0, 5))
ax.legend()
plt.show()
```

The archived parser recovered five objects in each arm. One few-shot object missed a required field. The practice evaluator below requires the entire reply to parse as JSON.

## Keep everything fixed except the examples

```python
instructions = (
    "Read the ticket. Return only JSON with source_id, item, and quote. "
    "Copy an explicitly named missing item and the exact sentence naming it. "
    "If no item is named, use null for both item and quote."
)
examples = [
    ("T01 | The blue badge is missing.", {"source_id": "T01", "item": "blue badge", "quote": "The blue badge is missing."}),
    ("T02 | The request is still pending.", {"source_id": "T02", "item": None, "quote": None}),
]
cases = [
    ("T17", "The report is pending. No item is listed.", None),
    ("T18", "The sample rack is missing. Staff checked storage.", "sample rack"),
    ("T19", "The access card is missing. Still checking the cabinet.", "access card"),
]

def make_messages(source_id, note, few_shot):
    messages = [{"role": "system", "content": instructions}]
    if few_shot:
        for ticket, result in examples:
            messages.extend([
                {"role": "user", "content": ticket},
                {"role": "assistant", "content": json.dumps(result)},
            ])
    messages.append({"role": "user", "content": f"{source_id} | {note}"})
    return messages

for few_shot in (False, True):
    print(json.dumps(make_messages(*cases[0][:2], few_shot), indent=2))
```

## Separate format, grounded evidence, and accuracy

The default run below uses three deliberately constructed practice responses. These are fixtures to check the evaluator. They do not measure either prompt. The optional branch sends both prompts to the same model using the same held-out tickets. A live run requires an API key and may incur provider charges. Add OPENAI_API_KEY in Colab Secrets or your local environment, then set LIVE to True.

```python
import os
from collections import Counter

LIVE = False
replies = [
    '{"source_id":"T17","item":"rack","quote":"No item is listed."}',
    '{"source_id":"T18","item":"sample rack","quote":"The sample rack is missing."}',
    'Sorry, the card seems to be missing.',
]

def evaluate(raw, source_id, note, expected):
    checks = dict(json=False, schema=False, evidence=False, correct=False)
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return checks
    checks["json"] = True
    if not isinstance(parsed, dict) or set(parsed) != {"source_id", "item", "quote"}:
        return checks
    if not isinstance(parsed["source_id"], str):
        return checks
    item, quote = parsed["item"], parsed["quote"]
    if not ((item is None and quote is None) or (isinstance(item, str) and isinstance(quote, str))):
        return checks
    checks["schema"] = True
    sentences = [part.strip() for part in note.split(".")[:-1]]
    checks["evidence"] = parsed["source_id"] == source_id and (
        item is None or (
            bool(item.strip()) and quote == f"The {item} is missing."
            and quote[:-1] in sentences
        )
    )
    checks["correct"] = checks["evidence"] and item == expected
    return checks

assert evaluate(replies[0], *cases[0]) == dict(json=True, schema=True, evidence=False, correct=False)
assert all(evaluate(replies[1], *cases[1]).values())
bad_quote = json.dumps({"source_id": "T18", "item": "rack", "quote": "The sample rack is missing."})
assert evaluate(bad_quote, *cases[1]) == dict(json=True, schema=True, evidence=False, correct=False)
wrong_source = replies[1].replace('"T18"', '"T17"')
assert evaluate(wrong_source, *cases[1]) == dict(json=True, schema=True, evidence=False, correct=False)
missed_item = '{"source_id":"T18","item":null,"quote":null}'
assert evaluate(missed_item, *cases[1]) == dict(json=True, schema=True, evidence=True, correct=False)


def read_api_key():
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        return api_key
    try:
        from google.colab import userdata
    except ImportError:
        raise RuntimeError("Set OPENAI_API_KEY in your local environment before enabling LIVE.") from None
    try:
        return userdata.get("OPENAI_API_KEY")
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        raise RuntimeError("Add OPENAI_API_KEY to Colab Secrets and grant notebook access.") from None


if LIVE:
    from openai import OpenAI

    client = OpenAI(api_key=read_api_key())
    runs = {}
    for few_shot in (False, True):
        runs["Few-shot" if few_shot else "Zero-shot"] = [
            client.chat.completions.create(
                model="gpt-4o-mini", temperature=0,
                messages=make_messages(source_id, note, few_shot),
            ).choices[0].message.content
            for source_id, note, _ in cases
        ]
else:
    runs = {"Practice fixtures only": replies}

for label, responses in runs.items():
    totals = Counter()
    check_rows = []
    for case, raw in zip(cases, responses):
        checks = evaluate(raw, *case)
        totals.update(k for k, passed in checks.items() if passed)
        check_rows.append(list(checks.values()))
        print(label, case[0], checks)
    print(label, dict(totals))
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.imshow(check_rows, vmin=0, vmax=1, cmap="Greens", aspect="auto")
    ax.set(xticks=range(4), xticklabels=list(checks),
           yticks=range(len(cases)), yticklabels=[case[0] for case in cases],
           title=label)
    for row, values in enumerate(check_rows):
        for column, passed in enumerate(values):
            ax.text(column, row, "Pass" if passed else "Fail", ha="center", va="center",
                    color="white" if passed else "black")
    plt.show()
```

In the practice grid, T17 parses but fails the evidence check. T18 passes because the source sentence and the named item agree. T19 needs a retry or review because the response fails to parse. Give Mina the accepted source ID and the rejection reasons. The practice notes use periods as sentence separators. The checker requires the whole template sentence, so a phrase buried in a longer sentence fails. Two nulls make no positive claim to verify. The expected item still determines whether an abstention was correct.
