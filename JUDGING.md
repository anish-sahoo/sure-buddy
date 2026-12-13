# Judging the pool

Every pooled paper gets a grade for how strongly it **contradicts** its query's thesis. These
grades become `data/qrels.txt`, which `scripts/evaluate.py` scores every system against, so
they're the ground truth for the whole project.

## Start

```bash
.venv/bin/python scripts/annotation.py serve --annotator bart
```

Open <http://127.0.0.1:8765>. The page only listens on your own machine. Stop it with Ctrl-C
and start it again whenever you like: every label is saved the moment you give it, and the page
opens at the first paper you haven't judged.

## What you see

One query at a time, with its **thesis** and its **narrative** (what counts as a
contradiction for this query), then one paper (title and abstract). Papers are shuffled and
shown without the system or rank that found them, so you can't tell which run they came from.
The left column shows each query's progress.

## The scale

| Label | Key | Meaning |
|---|---|---|
| **3** | `3` | Direct contradiction: the paper's central finding refutes the thesis |
| **2** | `2` | Substantial contradiction: refutes a major part of the thesis |
| **1** | `1` | Partial or mixed: mixed results, or refutes only a minor part |
| **0 · N** | `n` | Neutral: on topic without taking a side, or off topic |
| **0 · S** | `s` | Supports the thesis |

Grades 1-3 always mean stance C (contradicts). The page won't save a grade and stance that
disagree.

## Rules of thumb

- **Judge what the abstract says**, not what you know about the paper from elsewhere. The
  systems only see the abstract too.
- **Read the narrative.** It says which on-topic papers don't count (for q09, lunar effects on
  sleep are not "acting crazy").
- **Grade the contradiction, not the evidence.** A small study that flatly refutes the thesis is
  still a 3.
- **Two-part theses** (q03, q25, q30): refuting one half is usually a 2, unless the
  narrative says otherwise.
- **Random PubMed abstracts** are mixed in as distractors. Anything off topic is **0 · N**.
- **Unsure between two grades?** Pick one and write why in the rationale box (`r`, then
  `Esc`). It's optional, but it makes disagreements easy to look into later.

## Examples

| Paper | Label | Why |
|---|---|---|
| Wolraich 1995, sugar meta-analysis (q01) | 3 | Across double-blind trials, sugar had no effect on behavior |
| Ranehill 2015, power posing replication (q03) | 2 | No hormone effect, but people still felt more powerful: refutes one half |
| Cuddy 2018, p-curve of power posing (q03) | 1 | Drops the hormone claim, defends the effect on feelings |
| Carney 2010, the original power pose paper (q03) | 0 · S | Supports the thesis |
| Cajochen 2013, lunar cycle and sleep (q09) | 0 · N | On topic, but worse sleep isn't "acting crazy" |

## Keys

| Key | Does |
|---|---|
| `3` `2` `1` `n` `s` | Label the paper (then jump to the next unjudged one; untick the box to stay) |
| `←` `→` | Previous / next paper |
| `u` | Next unjudged paper, moving on to the next query when this one is done |
| `[` `]` | Previous / next query |
| `r`, `Esc` | Write a rationale, then leave the box (it saves) |
| `x` | Clear this paper's label |
| `?` | Show the instructions |

To change a label, go back to the paper and press a different key.

## When you're done

```bash
.venv/bin/python scripts/annotation.py status    # pool size and labels per query
git add data/judgments.jsonl data/qrels.txt
git commit -m "data: judgments for q01-q30"
```

You can also commit partway through; the files are always complete and valid.

The same labels can be made in a spreadsheet instead: `annotation.py export`, fill it in,
then `annotation.py import` (see `scripts/annotation.py --help`).
