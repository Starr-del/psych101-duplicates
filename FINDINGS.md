# Duplicated transcripts in Psych-101, and their effect on the train/test split

**Anish Sugan** (independent) · ORCID [0009-0003-2773-5242](https://orcid.org/0009-0003-2773-5242)

This document lists every claim made, the evidence for it, and how
confident that evidence allows anyone to be. It is written to be checked.
`verify_all.py` recomputes the numbers behind claims C1–C8 and marks each
one pass or fail. The figures in C9a are read from the Centaur repository's
public metadata and from the paper, not recomputed.

---

## Summary

In the Psych-101 experiment recorded as `kumar2023disentangling/exp1.csv`,
799 rows carrying 799 distinct participant identifiers contain 16 distinct
transcripts. Each transcript records between 195 and 1048 grid
coordinates, and rows sharing a transcript share every one of them in
order.

707 of those rows are in the training corpus and 92 are in the evaluation
set. Because the duplicate copies carry distinct identifiers, splitting by
participant separated the identifiers but not the data: all 92 evaluation
rows are byte-identical to rows in the training corpus.

That is 1.4% of the evaluation set. It does not overturn figures computed
across the whole of it.

---

## How to check this

```bash
pip install datasets huggingface_hub
huggingface-cli login            # Psych-101-test is gated
python verify_all.py
```

The core claim needs only the public dataset and about a minute:

```python
from datasets import load_dataset
ds = load_dataset("marcelbinz/Psych-101", split="train")
rows = [i for i, e in enumerate(ds["experiment"])
        if e == "kumar2023disentangling/exp1.csv"]
texts = [ds[i]["text"] for i in rows]
print(len(texts), "rows,", len(set(texts)), "distinct")
# 707 rows, 16 distinct
```

---

## Claims

Confidence is stated as **certain** (arithmetic on public data, no
interpretation), **strong** (an inference with no competing explanation I
can construct), or **hypothesis** (consistent with the evidence, not
established).

### C1 — One experiment's 16 transcripts are each repeated 49 or 50 times

`kumar2023disentangling/exp1.csv` holds 799 rows — 707 in the training
corpus, 92 in the evaluation set — containing 16 distinct transcripts.

Across both splits together the group sizes are fifteen groups of exactly
50 and one of 49: 16 × 50 = 800, and 799 rows are present.

Within the training corpus alone the groups look ragged (41, 41, 43, 43,
43, 44, 44, 44, 44, 44, 44, 45, 45, 46, 47, 49). That is an artefact of the
90/10 split removing a random tenth of each group, not a property of the
data. The regular structure is only visible with both splits in hand.

*Evidence*: MD5 of each row's `text` field. `verify_all.py` §2–3 and §7.
**Certain.**

### C2 — The duplication is of recorded responses, not of a shared task description

Each transcript contains 195–1048 responses inside the dataset's `<< >>`
markers, each a coordinate on a 7×7 grid. Rows sharing a transcript share
every response in order.

*Evidence*: `verify_all.py` §3 reports responses per row and the number of
distinct values at each position. **Certain.**

### C3 — Kumar's matches are not coincidental

The argument is structural.

Kumar's duplicate groups are flat and round: fifteen of
exactly 50 and one of 49. Chance collisions produce a decaying tail with
its mode at pairs; replication produces flat blocks at one size. Sorted by
the creation time encoded in each participant identifier, the groups appear
as sixteen unbroken runs:

```
Ax50 Bx49 Cx50 Dx50 Ex50 Fx50 Gx50 Hx50 Ix50 Jx50 Kx50 Lx50 Mx50 Nx50 Ox50 Px50
```

Not one row of 799 falls outside its block.

*Evidence*: group-size distributions and creation-order runs,
`verify_all.py` §3 and §7. **Strong**: an inference from structure with no
competing explanation I can construct.

*Note*: no statistical test is used and none is needed. Two earlier
attempts at one were wrong, and an earlier argument from the size of the
response space was removed (see Corrections 2 and 6). The claim rests on
structure alone.

### C4 — All 92 evaluation rows for this experiment are in the training corpus

The evaluation set contains 92 rows for this experiment, holding the same
16 transcripts. Every one is byte-identical to a training row.

*Evidence*: `verify_all.py` §4–5. Requires access to Psych-101-test.
**Certain.**

### C5 — The split by participant identifier was performed correctly

No `(experiment, participant)` pair appears on both sides of the split, in
this experiment or any other.

*Evidence*: `verify_all.py` §5. **Certain.**

This matters for how the finding should be read. The split procedure was
sound. It was defeated by duplication upstream of it, because identifiers
distinguish rows that the data does not.

### C6 — For this experiment, held-out evaluation measures recall, not prediction

Follows from C4 and C5. A model fine-tuned on these rows and then scored
on byte-identical copies is being asked to reproduce what it memorised.

**Strong.** The inference is direct, but what it implies for any published
figure depends on C9, which is unresolved.

### C7 — The scale is 1.4% of the evaluation set

92 rows of 6,561.

*Evidence*: `verify_all.py` §5. **Certain.**

Stated because it bounds the finding. This does not invalidate aggregate
results.

### C8 — The participant identifiers were generated programmatically

All 799 identifiers are version-1 UUIDs, sharing one network-card
identifier, spanning 11.68 seconds on 16 March 2024 — roughly 68 per
second. Sorted by the creation time they encode, the 16 transcripts form
16 contiguous runs. They are the only UUID identifiers in the corpus; the
other 75 experiment files use integers.

*Evidence*: `verify_all.py` §6–7. **Certain** as description.

Two consequences, both **strong**: in the public file the count of distinct
participant identifiers is not evidence of the number of participants,
since the identifiers were minted in a loop; and each copy
of a transcript was written consecutively, which is what a replication
loop produces.

A version-1 UUID timestamp is self-reported by the generating machine and
could in principle be wrong. Taken at face value, identifiers created in
2024 cannot originate in a study published in 2023 — though they could
have been assigned during any later processing, which is an ordinary and
legitimate step.

### C9a — The experiment is reported in the paper, as "Tile-revealing task"

> **STATUS: PENDING — do not assert.** Whether Centaur was trained and
> evaluated on the uploaded files or on corrected files is not known. If
> corrected files were used, the published figure below was **not** computed
> on duplicated rows, and this claim is withdrawn. Everything else in this
> section describes the public release only.
>
> **UNVERIFIED CITATION.** The table name and the values quoted below
> (0.5188, 0.2966, the rank and the mean) have not been checked against the
> published PDFs. On 24 November 2026 they could not be found in the text of
> the Nature Supplementary Information or the main paper. The main paper
> reports per-experiment held-out results in Figure 2a and Extended Data
> Table 1, which gives negative log-likelihoods, not pseudo-R². They may
> come from another version of the paper. Check them against the PDFs
> before relying on this section.

Row 21 of [`experiments.csv`](https://github.com/marcelbinz/Llama-3.1-Centaur-70B)
in the Centaur repository reads:

```
path             kumar2023disentangling/
paper_ref        Kumar, Dasgupta, ... & Griffiths (2023)
task_name        Tile-revealing task
task_type        Markov decision processes
num_actions      49
num_participants 799
num_choices      365565
```

"Tile-revealing task" is the label used in Supplementary Table 2, which
reports pseudo-R² on held-out participants as 0.5188 for Centaur against
0.2966 for Llama. That row is therefore computed on the 92 evaluation
rows shown in C4 to be byte-identical to training rows.

*Evidence*: the authors' own metadata file, mapping dataset path to the
name used in the paper. **Certain** as a mapping.

Two limits, both of which should be stated alongside it:

- The Centaur-minus-Llama gap for this row is 0.2222, which ranks 9th of
  the 40 rows in that table against a mean of 0.1497. It is above average
  but not anomalous, and **no claim is made that the overlap inflated it**.
- The row shows no cognitive-model comparison, and the paper states that
  Figure 2a includes only experiments where such a model was implemented.
  This is most likely a supplementary table entry rather than a main-text
  figure.

What is claimed is narrow: a published number described as measuring
prediction of held-out participants was computed entirely on rows
identical to training rows. The number is not alleged to be wrong. The
description of what it measures does not hold for this row.

### C9d — The paper's own statistics for this task match the duplicated training rows

The Supplementary Information of Binz et al. (Nature 644, 1002–1009) gives,
for the "Tile-revealing task", **1 experiment, 707 participants, 321,738
choices**.

In the public training split, `kumar2023disentangling/exp1.csv` has 707 rows
holding 16 distinct transcripts. Multiplying each transcript's number of
choices by the number of times it appears gives

    317x49 + 345x47 + 314x46 + 375x45 + 1048x45 + 312x44 + 694x44 + 470x44
    + 438x44 + 195x44 + 565x44 + 281x43 + 218x43 + 734x43 + 546x41 + 450x41
    = 321,738

which is the paper's figure exactly. The paper's task statistics therefore
match the duplicated public build, not a deduplicated one.

**What this shows.** The Supplementary Information's statistics for this task
are consistent with having been computed on the duplicated build, counting
707 repeated records as 707 participants.

**What it does not show.** Which files the model was trained and evaluated
on. The statistics could have been generated from the uploaded dataset when
the Supplementary Information was written, after training. It raises the
probability that training also used the duplicated build; it does not settle
it. C9a stays pending until the dataset's authors answer.

*Evidence*: the SI's task metadata (read 24 November 2026 from the Helmholtz
Munich repository copy of the Supplementary Information; **still to be
checked against the Nature PDF**) and the arithmetic above, using
per-sequence choice counts and copy counts from the public training split.
**Strong** as an arithmetic match; the inference about training is a
**hypothesis**. The per-sequence counts are not yet recomputed by
`verify_all.py`.

### C9 — Where the duplication originated

The public release of the original study,
[`sreejank/Abstract_Neural_Metamers`](https://github.com/sreejank/Abstract_Neural_Metamers),
contains one behavioural data file, `data/performancedata.csv`, with the
columns `abstraction, condition, member, performance` — one performance
score per participant per condition. It holds no trial-level selections at
all.

The coordinate sequences in Psych-101 therefore did not come from the
public release, and cannot be compared against it. **This question cannot
be settled from public data by anyone.** Only the original authors can say
whether their source data contains 707 distinct choice sequences or 16.

### C10 — A possible mechanism: matching by condition rather than by participant

The 799 rows divide into 16 groups of exactly 50, less one row. Fifty
participants in each of sixteen conditions — 800 recruited, 799 usable — is
an ordinary experimental design. If transcripts were matched to
participants at the level of condition rather than individually, every
participant in a condition would receive the same record, producing
precisely this structure. The public data file having a `condition` column
is consistent with it.

**Hypothesis.** Offered because it is testable, not because it is
established. Only the dataset's authors could test it.

---

## Not claimed

- **That `ruggeri2022globalizability` contains duplicated records.** It
  has 851 repeated transcripts, and 174 of its evaluation rows appear in
  training. Its group-size distribution — 611 pairs, 86 triples, 16 fours,
  5 fives — is the decaying tail that chance produces, qualitatively unlike
  kumar's flat block, and no claim of duplication is made about it.

  This is emphatically *not* a finding that ruggeri is clean, and the
  evidence available does not point that way. `verify_all.py` §3 measures
  about 61 bits of entropy across its 13 questions — some 2.4 × 10^18
  effectively distinct response patterns — under which chance explains
  approximately zero collisions among 4,416 rows. 989 are observed.

  Two arguments for ruggeri being coincidence have been tried and have
  failed: that the experiment offers few response options (it offers 26 at
  each question), and that non-uniform answering shrinks the effective
  space (the measured entropy is near-uniform). The only surviving
  distinction from kumar is the shape of the groups — a decaying tail
  topping out at five, against sixteen flat blocks of fifty. That
  difference is real but it is not an explanation.

  **Ruggeri is unresolved and deliberately out of scope.** It warrants the
  same treatment kumar received, as separate work. No claim about it,
  in either direction, should be drawn from this document.
- **That the overlap inflated the reported figure.** C9a establishes that
  a published number rests on these rows. It does not show the number is
  too high — the Centaur-minus-Llama gap for this row is unremarkable
  against the other 39, and a pseudo-R² of 0.5188 is not what verbatim
  memorisation would look like. The claim is about what the figure
  measures, not its magnitude.
- **That the corpus-wide aggregate is materially affected.** This is one of
  the 76 experiment files in the public training split, and 1.4% of the
  evaluation set's rows. The paper's own count of 160 experiments is not
  used here (see Correction 4).
- **That the base model's pretraining contamination is at issue.** The
  authors' own `contamination/contamination.py` tests whether Llama had
  memorised Psych-101 text before fine-tuning. That is a separate question
  and nothing here bears on it.
- **That Psych-101 contains 1,551 duplicate participant records.** 1,551
  is the count of excess rows (rows beyond the first of each distinct
  transcript) in the public training split. Of those, 691 are in kumar,
  which is the finding; 851 are in ruggeri, which is unresolved and out of
  scope (see above); and 9 are in two other experiment files, where the
  only repeats are pairs and nothing is claimed. The headline figure should
  not be quoted on its own.
- **Misconduct, or intent of any kind.** Nothing here supports that
  reading and it is not offered.

---

## Corrections made during this analysis

Recorded so a reader can see what was tried and discarded.

1. **A vocabulary-size heuristic for judging coincidence.** Counted
   distinct response values across a whole experiment rather than at each
   question, overstating the response space by many orders of magnitude.
   Discarded.
2. **A permutation test.** Broken twice: it restricted each experiment to
   its most common response length, which in kumar selected a single
   duplicate group and compared it against itself; and it shuffled each
   question independently, destroying the within-person consistency that
   makes human responses collide. It returned "chance" for kumar and
   "duplicated" for three experiments where chance is the right answer.
   Discarded entirely in favour of the group-size structure in C3.
3. **Adding exact and prefix match counts together.** The 636 prefix
   matches include the 399 exact ones, since a sequence is a prefix of
   itself. Strict prefixes number 237. The figure 1,035 appeared in an
   intermediate draft and is wrong.
4. **"160 experiments."** The public training split contains 76 distinct
   experiment files. The paper describes 160 experiments, and how those map
   onto files is not established here. Every denominator in this document
   is therefore stated in files or rows, never in "experiments".
5. **A claim that the UUID timestamps showed generation "in a short
   window."** The field first examined spans roughly eleven months. The
   11.68-second figure in C8 comes from decoding the full timestamp, and
   from a control across all 76 experiments that the first version omitted.
6. **Measuring kumar's response space from kumar's rows.** Circular: with
   16 distinct transcripts, no position can show more than 16 distinct
   answers, so the measurement is bounded by the duplication it was meant
   to characterise. The later replacement, taking the number of options
   from the authors' metadata, was dropped as well: C3 rests on the
   group structure alone.
7. **Arguing ruggeri's collisions were expected "because the response
   options are few."** They are not — 26 distinct answers appear at each
   question.
8. **Then arguing they were expected because answers are non-uniform.**
   Also wrong: the measured entropy is close to uniform, and the
   independence model predicts near-zero collisions where 989 occur.
   Ruggeri has now been called a finding once and coincidence once, on
   reasoning that did not survive either time. It is treated as
   unresolved, and no claim is made about it.
9. **Reading the group structure from the training split alone.** Doing so
   gave sizes of 41 to 49 and an estimate of "about 44 copies". With both
   splits the structure is fifteen groups of exactly 50 and one of 49 —
   the raggedness was the 90/10 split, not the data. Any structural claim
   about a Psych-101 experiment must be computed across both splits.

---

## Provenance

| | |
|---|---|
| Dataset | [`marcelbinz/Psych-101`](https://huggingface.co/datasets/marcelbinz/Psych-101), train split, 60,092 rows |
| Dataset | [`marcelbinz/Psych-101-test`](https://huggingface.co/datasets/marcelbinz/Psych-101-test), test split, 6,561 rows (gated) |
| Revisions | `Psych-101` `611565c66395e2787cd7e3305149bb75dc138024` (modified 2024-11-02) · `Psych-101-test` `88acfc178f3a41e2f323b1e0c0a5cd73bb02414d` (modified 2024-10-23) |
| Verified | `verify_all.py` last run 2026-09-20: 43 of 43 figures reproduced (Python 3.13.15, `datasets` 4.8.5, Linux x86_64). **Re-run due before publication:** [date of re-run; confirm both revision hashes above are unchanged] |
| Context | Binz et al., *A foundation model to predict and capture human cognition*, Nature **644**, 1002–1009 (2025), [doi:10.1038/s41586-025-09215-4](https://doi.org/10.1038/s41586-025-09215-4) |
| Original study | Kumar et al., *Disentangling Abstraction from Statistical Pattern Matching in Human and Machine Learning*, PLOS Comput Biol (2023), [doi:10.1371/journal.pcbi.1011316](https://doi.org/10.1371/journal.pcbi.1011316) |
| Metadata | [`experiments.csv`](https://github.com/marcelbinz/Llama-3.1-Centaur-70B), Centaur repository — maps dataset paths to the task names used in the paper |
| Method | MD5 of each row's `text`; responses extracted with `<<(.*?)>>`; UUID timestamps decoded from the version-1 layout |
| Requirements | `datasets`, `huggingface_hub`. No model, no GPU, a few minutes |

**Communication with the authors**: Marcel Binz and Sreejan Kumar were
emailed on 20 September 2026, before anything was made public. Their replies
are private and are not reproduced here. The question in C9a was put to Binz
on [date — fill in] and was unanswered as of [date — fill in].

**AI assistance**: this analysis was developed with Claude (Anthropic).
Every figure reported was produced by running the included script, and the
script is the authority — where it disagrees with this document, the
script is right and this document needs fixing.

**Licence**: CC0 / public domain. Reuse freely, without attribution.
