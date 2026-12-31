# Agent trace

The historical portion is an **action-level reconstruction** from policy revisions, proposal batches
and parameter selections. It records observable edits and choices. It contains no verbatim chat transcripts.
The streams have their own order. Their step numbers do not form one global timeline.

| File | Contents | Used by |
| --- | --- | --- |
| [agent.jsonl](agent.jsonl) | Condensed code changes, old and new values, source symbols | Readers and coding agents |
| [selections.jsonl](selections.jsonl) | Three sweep selections and 16 ordered population updates | `train.replay` |
| [edits.jsonl](edits.jsonl) | Three numerical edits to the arm policy in order | `train.replay` and `train.search` |
| [policy.sha256](policy.sha256) | Hash of the canonical parameter object | `train.replay` |
| [public_changes.jsonl](public_changes.jsonl) | Changes observed while assembling this public simulation curriculum | Readers |

## Reading a decision

All indices start at zero. For a sweep, `chosen` indexes the full batch. In the turn grid,
index 2 is the third narrow setting paired with the first spread setting. A stage resets its index
space. Within a stage, the index of a new proposal is `generation * batch + j`. Each `elite`
list can only refer to the previous survivors or to the current batch. Its order matters because
the next generation samples parents by position. The first survivor in the final generation
replaces that segment of the initializer.

Each `candidates_sha256` covers the ordered list of proposals for that row, including rejected
ones. The hash input is UTF-8 JSON with sorted object keys and compact separators. The final
hash covers the parameter object using the same encoding. These hashes do not cover source code
or a physical trajectory.

Run `python -m train.replay` to expand the recorded decisions to
`outputs/replay/proposals.jsonl`. For example, this extracts the selected lateral policy.

```python
import json
from pathlib import Path
rows = map(json.loads, Path("outputs/replay/proposals.jsonl").read_text().splitlines())
row = next(row for row in rows if row["group"] == "strafe")
print(row["proposals"][row["chosen"]])
```

## Recording a new run

`python -m train.search strafe --limit 4 --out outputs/first` creates a new trace.
Its `start` event identifies the initializer. Each `try` has parameters plus simulator
feedback and a loss, or an error. Each `retain` lists survivors in order. The `finish` event
identifies the saved parameters. A run can select different candidates from the historical
record because it optimizes the public training loss on the bundled model.
