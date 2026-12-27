# Duplicated transcripts in Psych-101, and their effect on the train/test split

**Anish Sugan** (independent) · ORCID [0009-0003-2773-5242](https://orcid.org/0009-0003-2773-5242)

This document lists every claim made, the evidence for it, and how
confident that evidence allows anyone to be. It is written to be checked.
`verify_all.py` recomputes the numbers behind claims C1–C8 and marks each
one pass or fail. The figures in C9a are read from the Centaur repository's
public metadata and from the paper, not recomputed by that script.
`check_original_study.py` recomputes the comparison in C9 and C10.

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

### C6 — For this experiment, the public split cannot test prediction of new people

Follows from C4 and C5. A model fine-tuned on these rows and then scored
on byte-identical copies is being tested on records it has already seen, so
the score cannot separate prediction from recall.

**Strong.** The inference is direct, but what it implies for any published
figure depends on which files were used in training, which the public data
cannot settle.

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

### C9a — The paper's statistics for this task match the duplicated training rows

The Centaur repository's
[`experiments.csv`](https://github.com/marcelbinz/Llama-3.1-Centaur-70B)
maps this dataset path to the name "Tile-revealing task". For that task the
Centaur preprint ([arXiv:2410.20268v3](https://arxiv.org/abs/2410.20268v3))
lists **1 experiment, 707 participants, 321,738 choices**.

In the public training split, `kumar2023disentangling/exp1.csv` has 707 rows
holding 16 distinct transcripts. Multiplying each transcript's number of
choices by the number of times it appears gives

    317x49 + 345x47 + 314x46 + 375x45 + 1048x45 + 312x44 + 694x44 + 470x44
    + 438x44 + 195x44 + 565x44 + 281x43 + 218x43 + 734x43 + 546x41 + 450x41
    = 321,738

which is the listed figure exactly. **Strong**: these statistics were computed
on the duplicated rows, counting 707 repeated records as 707 participants.

**A second public figure does not match.** The same `experiments.csv` lists
799 participants and 365,565 choices for this task. All 799 duplicated rows
together hold between 364,052 and 364,905 choices, depending on which
transcript is the one with 49 copies. So 365,565 was not counted from the
duplicated rows, which suggests that more than one version of this
experiment's data has existed.

**What this does not show.** Which version the model was trained or evaluated
on. The public data cannot settle it.

**The task has a reported held-out score.** Table 1 of the preprint's
Supplementary Information, "Full negative log-likelihoods on held-out
participants", lists the Tile-revealing task at 1.8713 for Centaur and 2.7380
for Llama. The Nature version has a table with the same description (Extended
Data Table 1); its rows were not checked here. If that score was computed on
the public test file, all 92 rows behind it are copies of public training rows.
Whether it was is not known, and no claim is made that the score is too high.

### C9 — The original study's public data has the same group structure, but distinct people

The public release of the original study,
[`sreejank/Abstract_Neural_Metamers`](https://github.com/sreejank/Abstract_Neural_Metamers),
contains `data/performancedata.csv`, with one performance score per person. It
holds no trial-level choices, so the sequences themselves cannot be compared.
Two things can be:

- **Group sizes.** The file has 799 human rows in 16 groups (8 abstractions x 2
  conditions). Fifteen groups have 50 people and one has 49. In file order the
  group of 49 is second. In Psych-101, sorted by identifier creation time, the
  block of 49 is also second.
- **Scores.** Within every one of the 16 groups, every person's score is
  different. Scores are based on the tiles each person revealed, and everyone
  in a condition played the same grids, so identical choice sequences would be
  expected to give identical scores.

The published paper describes the same design: sixteen conditions, 50
participants in each, and each participant in only one condition
([doi:10.1371/journal.pcbi.1011316](https://doi.org/10.1371/journal.pcbi.1011316)).
It reports 800 participants; the public file has 799 human rows.

*Evidence*: `check_original_study.py`. **Certain** as description. **Strong**
that the original study recorded different behaviour from different people, and
that the duplication was introduced afterwards.

### C10 — A likely mechanism: one record repeated for everyone in a condition

The 16 blocks in Psych-101 match the study's 16 abstraction-by-condition
groups in number, size and position. The simplest explanation is that, when the
transcripts were built, one person's record was written out for every member of
their group.

**Strong** that each block corresponds to one group. **Hypothesis** as to the
step that caused it, because the processing code was not examined.

---

## Not claimed

- **That `ruggeri2022globalizability` contains duplicated records.** It
  has 851 repeated transcripts, and 174 of its evaluation rows appear in
  training. Its group-size distribution — 611 pairs, 86 triples, 16 fours,
  5 fives — is a decaying tail, unlike kumar's flat blocks, and no claim of
  duplication is made about it.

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
- **That the overlap inflated any reported figure.** A held-out score is
  reported for this task (C9a), but nothing here shows that it is too high, or
  which version of the files it was computed on.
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

10. **Saying the origin could not be examined from public data.** Earlier
   versions, including the first one published on 27 December 2026, said only
   the original authors could say whether the source data held 16 distinct
   sequences. The original study's public scores had not been compared group by
   group. They bear directly on it (C9), and C10 was strengthened as a result.
11. **Describing the 8B run as a replication of the headline result.** The
   README did so until 27 December 2026. That run scored rows from the public
   *training* split, not from held-out people. The
   paper's headline result is on held-out participants. The run shows only that
   the released 8B adapter fits those rows better than its base model does.

---

## Provenance

| | |
|---|---|
| Dataset | [`marcelbinz/Psych-101`](https://huggingface.co/datasets/marcelbinz/Psych-101), train split, 60,092 rows |
| Dataset | [`marcelbinz/Psych-101-test`](https://huggingface.co/datasets/marcelbinz/Psych-101-test), test split, 6,561 rows (gated) |
| Revisions | `Psych-101` `611565c66395e2787cd7e3305149bb75dc138024` (modified 2024-11-02) · `Psych-101-test` `88acfc178f3a41e2f323b1e0c0a5cd73bb02414d` (modified 2024-10-23) |
| Verified | `verify_all.py` last run 2026-12-27: 43 of 43 figures reproduced at the revisions above (Python 3.13.18, `datasets` 5.0.1, Linux x86_64). An earlier run on 2026-09-20 gave the same result (Python 3.13.15, `datasets` 4.8.5); its output is saved in `notebooks/01_verify_all.ipynb`. |
| Context | Binz et al., *A foundation model to predict and capture human cognition*, Nature **644**, 1002–1009 (2025), [doi:10.1038/s41586-025-09215-4](https://doi.org/10.1038/s41586-025-09215-4) |
| Original study | Kumar et al., *Disentangling Abstraction from Statistical Pattern Matching in Human and Machine Learning*, PLOS Comput Biol (2023), [doi:10.1371/journal.pcbi.1011316](https://doi.org/10.1371/journal.pcbi.1011316) |
| Metadata | [`experiments.csv`](https://github.com/marcelbinz/Llama-3.1-Centaur-70B), Centaur repository — maps dataset paths to the task names used in the paper |
| Statistics in C9a | Preprint [arXiv:2410.20268v3](https://arxiv.org/abs/2410.20268v3) and `experiments.csv`, read 27 December 2026 |
| Method | MD5 of each row's `text`; responses extracted with `<<(.*?)>>`; UUID timestamps decoded from the version-1 layout |
| Requirements | `datasets`, `huggingface_hub`. No model, no GPU, a few minutes |

**Communication with the authors**: Marcel Binz and Sreejan Kumar were
emailed on 20 September 2026, before anything was made public. Their replies
are private and are not reproduced here.

**AI assistance**: this analysis was developed with Claude (Anthropic).
The figures in C1–C8 come from `verify_all.py`, and those in C9 and C10 from
`check_original_study.py`. C9a combines those counts with figures read from the
preprint. Where a script's numbers disagree with this document, the numbers are
right. The explanatory text printed by `verify_all.py` was written before the
comparison in C9, and says the origin cannot be examined from public data; C9
and C10 supersede it.

**Licence**: CC0 / public domain. Reuse freely, without attribution.
