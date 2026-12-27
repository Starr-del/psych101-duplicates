#!/usr/bin/env python3
"""
Verification harness: duplication and train/test overlap in Psych-101
=====================================================================

This script recomputes every quantitative claim made in FINDINGS.md and
reports each one PASS or FAIL against the value we published. It is meant
to be run by someone checking the work, not by the person who did it.

    pip install datasets huggingface_hub
    huggingface-cli login          # Psych-101-test is gated
    python verify_all.py

Without access to Psych-101-test, sections 1-4 and 7-8 still run and the
overlap sections are skipped with a notice. The central duplication claim
does not depend on the gated dataset.

No GPU. No model. Runs in a few minutes, mostly download time.

Datasets
    marcelbinz/Psych-101        (public)
    marcelbinz/Psych-101-test   (gated: request access on the dataset page)

Context
    Binz et al., "A foundation model to predict and capture human
    cognition", Nature 644, 1002-1009 (2025).
    doi:10.1038/s41586-025-09215-4

Author       Anish Sugan (independent), ORCID 0009-0003-2773-5242
AI assistance This script and the analysis behind it were developed with
             Claude (Anthropic). Every figure below is produced by running
             the code, not asserted.
License      CC0 / public domain. Reuse without attribution.
"""

import collections
import datetime
import hashlib
import platform
import re
import sys
import uuid

try:
    import datasets
    from datasets import load_dataset
    from huggingface_hub import dataset_info
except ImportError:
    sys.exit("pip install datasets huggingface_hub")


TRAIN_REPO = "marcelbinz/Psych-101"
TEST_REPO = "marcelbinz/Psych-101-test"
K = "kumar2023disentangling/exp1.csv"
R = "ruggeri2022globalizability/exp1.csv"
UUID_EPOCH = 0x01b21dd213814000       # 100ns ticks, 1582-10-15 -> 1970-01-01


# ----------------------------------------------------------------------
# every published number, in one place
# ----------------------------------------------------------------------
EXPECTED = {
    # corpus shape
    "train_rows": 60092,
    "train_distinct": 58541,
    "train_excess": 1551,
    "train_experiments": 76,
    "test_rows": 6561,
    "test_distinct": 6472,
    "test_excess": 89,

    # per-experiment duplication, training split
    "kumar_train_rows": 707,
    "kumar_train_distinct": 16,
    "ruggeri_train_rows": 11937,
    "ruggeri_train_distinct": 11086,
    "wulffdesc_train_rows": 1981,
    "wulffdesc_train_distinct": 1973,
    "wulffsamp_train_rows": 3942,
    "wulffsamp_train_distinct": 3941,

    # per-experiment duplication, evaluation split
    "kumar_test_rows": 92,
    "kumar_test_distinct": 16,
    "ruggeri_test_rows": 1295,
    "ruggeri_test_distinct": 1282,

    # group-size structure
    "kumar_group_sizes": [41, 41, 43, 43, 43, 44, 44, 44, 44, 44, 44,
                          45, 45, 46, 47, 49],
    "kumar_largest_group": 49,
    "ruggeri_largest_group": 5,
    "ruggeri_pairs": 611,

    # train/test overlap
    "overlap_exact": 266,
    "overlap_normalised": 266,
    "overlap_choiceseq": 399,
    "overlap_prefix_total": 636,
    "overlap_kumar": 92,
    "overlap_ruggeri": 174,
    "shared_exp_participant_pairs": 0,

    # kumar across the split
    "kumar_distinct_overall": 16,
    "kumar_shared_transcripts": 16,
    "kumar_leaked_pct": 100.0,
    "kumar_total_ids": 799,

    # identifier forensics
    "uuid_experiments": 1,
    "integer_experiments": 75,
    "kumar_uuid_version": 1,
    "kumar_uuid_nodes": 1,
    "kumar_uuid_node": "847bebf4fed0",
    "kumar_uuid_span_seconds": 11.68,
    "kumar_uuid_first": "2024-03-16 01:46:36",
    "kumar_uuid_last": "2024-03-16 01:46:48",
    "kumar_block_runs": 16,
}

RESULTS = []


def check(key, got, tol=0):
    """Compare a computed value against the published one."""
    want = EXPECTED[key]
    if isinstance(want, float) or tol:
        ok = abs(float(got) - float(want)) <= (tol or 0.01)
    else:
        ok = got == want
    RESULTS.append((key, want, got, ok))
    flag = "PASS" if ok else "**FAIL**"
    shown_got = got if not isinstance(got, list) else f"{got}"
    shown_want = want if not isinstance(want, list) else f"{want}"
    print(f"  [{flag}] {key:<32} published {shown_want}  ->  computed {shown_got}")
    return ok


def rule(t):
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
norm = lambda t: re.sub(r"\s+", " ", t).strip()
chs = lambda t: tuple(c.strip() for c in re.findall(r"<<(.*?)>>", t, flags=re.S))


# ======================================================================
# 0. provenance
# ======================================================================
rule("0. PROVENANCE -- what was actually run, and against what")

print(f"\nrun at             : {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%d %H:%M:%S} UTC")
print(f"python             : {platform.python_version()}")
print(f"datasets           : {datasets.__version__}")
print(f"platform           : {platform.platform()}")

for repo in (TRAIN_REPO, TEST_REPO):
    try:
        info = dataset_info(repo)
        print(f"{repo:<26} revision {info.sha}")
        if info.last_modified:
            print(f"{'':<26} modified {info.last_modified:%Y-%m-%d}")
    except Exception as exc:
        print(f"{repo:<26} (could not read metadata: {type(exc).__name__})")

print("""
If a revision above differs from the one recorded in FINDINGS.md, the
dataset has changed since the analysis and any mismatch below may reflect
that rather than an error.
""")

# ======================================================================
# load
# ======================================================================
print(f"loading {TRAIN_REPO} (~860 MB)...")
train = load_dataset(TRAIN_REPO, split="train")

HAVE_TEST = True
try:
    from datasets import get_dataset_split_names
    splits = get_dataset_split_names(TEST_REPO)
    test = load_dataset(TEST_REPO, split=splits[0])
except Exception as exc:
    HAVE_TEST = False
    test = None
    print(f"\n*** {TEST_REPO} unavailable ({type(exc).__name__}).")
    print("*** Overlap sections will be skipped. Request access at")
    print(f"*** https://huggingface.co/datasets/{TEST_REPO}")

TRt, TRe, TRp = train["text"], train["experiment"], train["participant"]
if HAVE_TEST:
    TEt, TEe, TEp = test["text"], test["experiment"], test["participant"]

by_exp = collections.defaultdict(list)
for i, e in enumerate(TRe):
    by_exp[e].append(i)


# ======================================================================
# 1. corpus shape
# ======================================================================
rule("1. CORPUS SHAPE AND OVERALL DUPLICATION")
print()

tr_h = [md5(t) for t in TRt]
check("train_rows", len(TRt))
check("train_distinct", len(set(tr_h)))
check("train_excess", len(tr_h) - len(set(tr_h)))
check("train_experiments", len(by_exp))

if HAVE_TEST:
    te_h = [md5(t) for t in TEt]
    check("test_rows", len(TEt))
    check("test_distinct", len(set(te_h)))
    check("test_excess", len(te_h) - len(set(te_h)))


# ======================================================================
# 2. per-experiment duplication
# ======================================================================
rule("2. DUPLICATION BY EXPERIMENT")
print()


def exp_shape(texts):
    h = [md5(t) for t in texts]
    return len(h), len(set(h))


for label, exp in (("kumar", K), ("ruggeri", R),
                   ("wulffdesc", "wulff2018description/exp1.csv"),
                   ("wulffsamp", "wulff2018sampling/exp1.csv")):
    n, u = exp_shape([TRt[i] for i in by_exp[exp]])
    check(f"{label}_train_rows", n)
    check(f"{label}_train_distinct", u)

if HAVE_TEST:
    print()
    for label, exp in (("kumar", K), ("ruggeri", R)):
        texts = [TEt[j] for j, e in enumerate(TEe) if e == exp]
        n, u = exp_shape(texts)
        check(f"{label}_test_rows", n)
        check(f"{label}_test_distinct", u)

print("\nfull table of every experiment showing any duplication:\n")
print(f"  {'experiment':<44}{'rows':<8}{'unique':<9}{'excess':<9}{'largest group'}")
print("  " + "-" * 76)
table = []
for e, idx in by_exp.items():
    g = collections.Counter(md5(TRt[i]) for i in idx)
    if len(g) == len(idx):
        continue
    table.append((len(idx) - len(g), e, len(idx), len(g), max(g.values())))
for excess, e, n, u, big in sorted(table, reverse=True):
    print(f"  {e[:42]:<44}{n:<8}{u:<9}{excess:<9}x{big}")


# ======================================================================
# 3. group-size structure
# ======================================================================
rule("3. GROUP-SIZE STRUCTURE -- coincidence versus copying")
print("""
Chance collisions produce a long tail dominated by groups of two.
Replicated records produce a flat block at some large group size.
This distinction carries the argument; no statistical test is used.
""")

kg = collections.Counter(md5(TRt[i]) for i in by_exp[K])
check("kumar_group_sizes", sorted(kg.values()))
check("kumar_largest_group", max(kg.values()))

rg = collections.Counter(md5(TRt[i]) for i in by_exp[R])
rsizes = collections.Counter(v for v in rg.values() if v > 1)
check("ruggeri_largest_group", max(rg.values()))
check("ruggeri_pairs", rsizes.get(2, 0))

print(f"\n  kumar   group sizes : {sorted(kg.values())}")
print(f"  ruggeri group sizes : "
      f"{', '.join(f'{k} x{v}' for k, v in sorted(rsizes.items(), reverse=True))}")
print("""
  Read the ruggeri line as a decaying tail: hundreds of pairs, fewer
  triples, a handful of larger groups. That is what coincidence looks
  like in a short questionnaire. Kumar has no tail at all.
""")

print("""  How many collisions would chance alone produce?

  For each question, the empirical spread of answers gives its Shannon
  entropy. Summing those across questions gives the number of effectively
  distinct response patterns, which is far smaller than the raw count of
  options because people answer predictably. From that, the birthday
  formula gives expected collisions.

  This assumes answers at different questions are independent. They are
  not -- people are consistent -- and correlation only produces MORE
  collisions. So the figure below is a LOWER BOUND on what chance explains.
  Where observed collisions fall below it, chance suffices. Where they rise
  above it, the test is inconclusive rather than damning.

  NOTE: this calculation is invalid for kumar. With only 16 distinct
  transcripts, no question can show more than 16 distinct answers, so the
  entropy is measured from the very duplication under examination. Kumar's
  response space is stated from the task design instead: the instructions
  specify coordinates from 0 to 6 on each axis, i.e. 49 possible answers
  per choice, across a median of 375 choices.
""")

print(f"  {'experiment':<40}{'rows':<7}{'questions':<11}{'eff. patterns':<15}"
      f"{'chance >=':<11}{'observed'}")
print("  " + "-" * 88)
for e in (R, "wulff2018description/exp1.csv", "wulff2018sampling/exp1.csv", K):
    seqs = [chs(TRt[i]) for i in by_exp[e]]
    lens = collections.Counter(len(s) for s in seqs)
    L, _ = lens.most_common(1)[0]
    rows_e = [s for s in seqs if len(s) == L]
    n = len(rows_e)
    if L == 0 or n < 20:
        print(f"  {e[:38]:<40}{n:<7}{L:<11}(too few rows at the modal length)")
        continue

    bits = 0.0
    for p in range(L):
        counts = collections.Counter(s[p] for s in rows_e)
        for c in counts.values():
            q = c / n
            bits -= q * (q and __import__("math").log2(q))
    space = 2 ** bits
    chance = (n * (n - 1) / 2) / space if space > 0 else float("inf")
    observed = n - len({tuple(s) for s in rows_e})
    note = "  <- invalid, see note above" if e == K else ""
    print(f"  {e[:38]:<40}{n:<7}{L:<11}{space:<15.3g}{chance:<11.1f}{observed}{note}")


# ======================================================================
# 4. train/test overlap
# ======================================================================
if HAVE_TEST:
    rule("4. OVERLAP ACROSS THE TRAIN/TEST BOUNDARY")
    print()

    tr_exact = collections.defaultdict(list)
    tr_normal = collections.defaultdict(list)
    tr_cseq = collections.defaultdict(list)
    for i, t in enumerate(TRt):
        tr_exact[md5(t)].append(i)
        tr_normal[md5(norm(t))].append(i)
        c = chs(t)
        if len(c) >= 5:
            tr_cseq[md5("\x1f".join(c))].append(i)

    hits_exact = [j for j, t in enumerate(TEt) if md5(t) in tr_exact]
    hits_norm = [j for j, t in enumerate(TEt) if md5(norm(t)) in tr_normal]
    hits_cseq = []
    for j, t in enumerate(TEt):
        c = chs(t)
        if len(c) >= 5 and md5("\x1f".join(c)) in tr_cseq:
            hits_cseq.append(j)

    check("overlap_exact", len(hits_exact))
    check("overlap_normalised", len(hits_norm))
    check("overlap_choiceseq", len(hits_cseq))

    by_e = collections.Counter(TEe[j] for j in hits_exact)
    check("overlap_kumar", by_e.get(K, 0))
    check("overlap_ruggeri", by_e.get(R, 0))

    # prefix containment -- NOTE: this set CONTAINS the exact matches
    tr_seqs, index = [], collections.defaultdict(list)
    for i, t in enumerate(TRt):
        c = chs(t)
        if len(c) < 5:
            continue
        tr_seqs.append((i, c))
        index[c[:15]].append(len(tr_seqs) - 1)

    prefix = []
    for j, t in enumerate(TEt):
        c = chs(t)
        if len(c) < 5:
            continue
        for slot in index.get(c[:15], []):
            _, tc = tr_seqs[slot]
            if tc[:len(c)] == c or c[:len(tc)] == tc:
                prefix.append(j)
                break
    check("overlap_prefix_total", len(prefix))

    print(f"""
  IMPORTANT: the {len(prefix)} prefix matches INCLUDE the {len(hits_cseq)} exact
  choice-sequence matches, because a sequence is a prefix of itself.
  Strict prefixes only: {len(prefix) - len(hits_cseq)}. Do not add these figures together.
""")

    print(f"  overlap by experiment (exact text):\n")
    print(f"  {'experiment':<46}{'test rows also in train'}")
    print("  " + "-" * 70)
    for e, n in by_e.most_common():
        print(f"  {e[:44]:<46}{n}")

    print("""
  Only the kumar rows are treated as a finding. The ruggeri matches sit
  in an experiment whose group-size structure (section 3) is consistent
  with chance, and are not claimed as duplication.
""")

    # ------------------------------------------------------------------
    rule("5. kumar2023disentangling/exp1.csv ACROSS THE SPLIT")
    print()

    tri = by_exp[K]
    tei = [j for j, e in enumerate(TEe) if e == K]
    trh = {md5(TRt[i]) for i in tri}
    teh = {md5(TEt[j]) for j in tei}

    check("kumar_distinct_overall", len(trh | teh))
    check("kumar_shared_transcripts", len(trh & teh))

    leaked = sum(1 for j in tei if md5(TEt[j]) in trh)
    check("kumar_leaked_pct", 100 * leaked / len(tei), tol=0.05)

    shared_pairs = (set(zip(TRe, TRp)) & set(zip(TEe, TEp)))
    check("shared_exp_participant_pairs", len(shared_pairs))

    print(f"""
  {leaked} of {len(tei)} evaluation rows for this experiment are byte-identical
  to a row in the training corpus.

  Zero (experiment, participant) pairs appear on both sides, so the split
  by participant identifier was performed correctly. It provided no
  protection because the duplicate copies carry distinct identifiers.

  Scale: {len(tei)} of {len(TEt):,} evaluation rows = {100*len(tei)/len(TEt):.2f}% of the evaluation set.
""")
else:
    rule("4-5. OVERLAP SECTIONS SKIPPED (no access to Psych-101-test)")


# ======================================================================
# 6. identifier forensics
# ======================================================================
rule("6. PARTICIPANT IDENTIFIER FORMAT ACROSS THE CORPUS")
print()


def classify(s):
    s = str(s)
    try:
        return f"uuid v{uuid.UUID(s).version}"
    except Exception:
        pass
    if re.fullmatch(r"-?\d+", s):
        return "integer"
    if re.fullmatch(r"\d+\.\d+", s):
        return "float"
    return "other"


fmt = {e: collections.Counter(classify(TRp[i]) for i in idx).most_common(1)[0][0]
       for e, idx in by_exp.items()}
counts = collections.Counter(fmt.values())
check("uuid_experiments", counts.get("uuid v1", 0))
check("integer_experiments", counts.get("integer", 0))
print(f"\n  identifier formats across {len(by_exp)} experiments: {dict(counts)}")
print(f"  experiments using UUIDs: "
      f"{[e for e, f in fmt.items() if f.startswith('uuid')]}")

ids = [TRp[i] for i in by_exp[K]]
if HAVE_TEST:
    ids += [TEp[j] for j, e in enumerate(TEe) if e == K]
    check("kumar_total_ids", len(ids))
else:
    print(f"  [skip] kumar_total_ids               published 799 counts train+test; "
          f"train alone is {len(ids)}")

ts, nodes, versions = [], set(), set()
for x in ids:
    try:
        u = uuid.UUID(str(x))
    except Exception:
        continue
    versions.add(u.version)
    nodes.add(f"{u.node:012x}")
    ts.append((u.time - UUID_EPOCH) / 1e7)

check("kumar_uuid_version", versions.pop() if len(versions) == 1 else list(versions))
check("kumar_uuid_nodes", len(nodes))
check("kumar_uuid_node", next(iter(nodes)) if len(nodes) == 1 else "multiple")

lo, hi = min(ts), max(ts)
fmt_t = lambda x: f"{datetime.datetime.fromtimestamp(x, datetime.timezone.utc):%Y-%m-%d %H:%M:%S}"
check("kumar_uuid_span_seconds", round(hi - lo, 2), tol=0.05)
check("kumar_uuid_first", fmt_t(lo))
check("kumar_uuid_last", fmt_t(hi))

print(f"""
  All {len(ts)} identifiers are version-1 UUIDs, which encode the network
  card and the time of generation. They share one node and span
  {hi-lo:.2f} seconds -- about {len(ts)/(hi-lo):.0f} per second.

  Kumar et al. was published in 2023. Identifiers generated on
  {fmt_t(lo)[:10]} cannot have come from that study's data collection,
  though they could have been assigned during any later processing.
""")


# ======================================================================
# 7. creation order
# ======================================================================
rule("7. DO THE DUPLICATE GROUPS FORM BLOCKS IN CREATION ORDER?")
print()

recs = [(TRp[i], TRt[i]) for i in by_exp[K]]
if HAVE_TEST:
    recs += [(TEp[j], TEt[j]) for j, e in enumerate(TEe) if e == K]

rows = []
for pid, txt in recs:
    try:
        t = (uuid.UUID(str(pid)).time - UUID_EPOCH) / 1e7
    except Exception:
        continue
    rows.append((t, md5(txt)))
rows.sort()

labels, seq = {}, []
for _, h in rows:
    labels.setdefault(h, chr(ord("A") + len(labels)))
    seq.append(labels[h])

runs = 1 + sum(1 for a, b in zip(seq, seq[1:]) if a != b)
check("kumar_block_runs", runs)

compressed = []
cur, n = seq[0], 0
for s in seq:
    if s == cur:
        n += 1
    else:
        compressed.append(f"{cur}x{n}")
        cur, n = s, 1
compressed.append(f"{cur}x{n}")

print(f"\n  sorted by identifier creation time, transcripts appear as:")
print(f"  {' '.join(compressed)}")
print(f"""
  {runs} runs for {len(labels)} distinct transcripts means each transcript was
  written out consecutively. Fully interleaved data would approach
  {len(rows)} runs.
""")


# ======================================================================
# summary
# ======================================================================
rule("SUMMARY")
passed = sum(1 for *_, ok in RESULTS if ok)
print(f"\n  {passed} of {len(RESULTS)} published figures reproduced.\n")
bad = [r for r in RESULTS if not r[-1]]
if bad:
    print("  MISMATCHES:")
    for key, want, got, _ in bad:
        print(f"    {key:<34} published {want}  computed {got}")
    print("\n  A mismatch may mean the dataset changed; compare the revision")
    print("  hashes in section 0 against those recorded in FINDINGS.md.")
else:
    print("  No mismatches.")

print("""
WHAT THIS SCRIPT DOES NOT ESTABLISH
-----------------------------------
  * Where the duplication originated. The public release of the original
    study (github.com/sreejank/Abstract_Neural_Metamers) contains only
    condition-level performance summaries -- no trial-level selections --
    so the trial data in Psych-101 cannot be compared against it. Only
    the original authors can say whether their source data holds 707
    distinct choice sequences or 16.
  * That ruggeri2022globalizability contains duplicated records. Its
    group-size structure is consistent with chance and it is NOT claimed.
  * Any effect on figures reported in the Nature paper. Whether
    kumar2023disentangling contributes to a published number is a
    separate question this script does not address.
  * Intent of any kind. Nothing here is an allegation of misconduct.
""")