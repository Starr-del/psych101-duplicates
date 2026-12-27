# Duplicated transcripts in Psych-101

**Anish Sugan** (independent) · ORCID [0009-0003-2773-5242](https://orcid.org/0009-0003-2773-5242)

One experiment in the public Psych-101 dataset (`kumar2023disentangling/exp1.csv`)
contains 799 rows that look like 799 different people but hold only **16 distinct
records**. Because the copies carry different participant IDs, splitting the data
by participant did not separate them: **all 92 held-out test rows for this experiment
are exact copies of training rows**. That is about 1.4% of the evaluation set.

The original study's own public data shows 799 people in 16 groups, with a
different score for every person within each group. The group sizes match the 16
repeated blocks exactly. That points to the copying having happened when the
study was converted for Psych-101, not in the study itself.

The dataset's authors were contacted before this was made public. Whether the
published Centaur model was trained and evaluated on the uploaded files or on
corrected ones **cannot be settled from the public data**, and nothing here claims the paper's headline
results are wrong.

## Check it yourself (about a minute)

```python
from datasets import load_dataset
ds = load_dataset("marcelbinz/Psych-101", split="train")
rows = [i for i, e in enumerate(ds["experiment"]) if e == "kumar2023disentangling/exp1.csv"]
texts = [ds[i]["text"] for i in rows]
print(len(texts), "rows,", len(set(texts)), "distinct")   # 707 rows, 16 distinct
```

To recompute every headline number, run `verify_all.py` (or
`notebooks/01_verify_all.ipynb` in Colab). It needs a free Hugging Face login and
access to the gated `Psych-101-test` dataset for the overlap sections. No GPU.

## What is here

| File | What it does |
|---|---|
| [`FINDINGS.md`](FINDINGS.md) | Every claim, its evidence, how confident the evidence allows anyone to be, what is **not** claimed, and the errors I made and corrected along the way. Start here. |
| `verify_all.py` | Recomputes the numbers behind claims C1–C8 and marks each pass or fail. |
| `check_original_study.py` | Compares the 16 blocks with the original study's public data. No login needed. |
| `notebooks/01_verify_all.ipynb` | The same script for Colab, with the output of the 20 September 2026 run. A re-run on 27 December 2026 gave the same results. |
| `notebooks/06_centaur_8b_replication.ipynb` | Compares the released 8B model with its base model on 200 rows of the public **training** split. Not a replication of the paper's held-out result. GPU, free Colab T4. |
| `archive/` | The raw working notebook, kept as it was, including analyses I later discarded (listed under *Corrections* in FINDINGS). |

## What this does not show

- That the paper's reported numbers are inflated. The overlap affects one experiment
  and 1.4% of the evaluation rows.
- Exactly which processing step caused the duplication.
- Any intent. Nothing here is an allegation of misconduct.

## AI assistance

This analysis was developed with Claude (Anthropic). Figures come from
running the code in this repository or are read from the cited public sources. Where a
script's numbers disagree with the prose, the numbers are right.

## Licence

CC0 / public domain. Reuse freely, without attribution.
