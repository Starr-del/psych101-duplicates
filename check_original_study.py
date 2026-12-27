"""
Compare the block structure of kumar2023disentangling/exp1.csv in Psych-101
with the public data of the original study.

No login, no GPU, standard library only.

    python check_original_study.py                  (downloads the file)
    python check_original_study.py performancedata.csv
"""
import collections
import csv
import io
import sys
import urllib.request

URL = ("https://raw.githubusercontent.com/sreejank/Abstract_Neural_Metamers/"
       "0ab657aeb5421d604be721bd5d21d6d4493f535f/data/performancedata.csv")

# Printed by verify_all.py section 7: block sizes in identifier creation order.
PSYCH101_BLOCKS = [50, 49] + [50] * 14

# Responses per transcript and copies in the public training split (FINDINGS C9a).
CHOICES = [317, 345, 314, 375, 1048, 312, 694, 470,
           438, 195, 565, 281, 218, 734, 546, 450]
TRAIN_COPIES = [49, 47, 46, 45, 45, 44, 44, 44, 44, 44, 44, 43, 43, 43, 41, 41]

if len(sys.argv) > 1:
    raw = open(sys.argv[1], encoding="utf-8").read()
else:
    raw = urllib.request.urlopen(URL).read().decode("utf-8")

humans = [r for r in csv.DictReader(io.StringIO(raw)) if r["member"] == "Human"]
groups = collections.OrderedDict()
for r in humans:
    groups.setdefault((r["abstraction"], r["condition"]), []).append(r["performance"])

print("human rows in the original study's public file:", len(humans))
print("abstraction x condition groups:", len(groups))
for key, scores in groups.items():
    print(f"  {key[0]:<10} {key[1]:<9} rows {len(scores)}   "
          f"distinct scores {len(set(scores))}")

sizes = [len(s) for s in groups.values()]
print("group sizes in file order      :", sizes)
print("Psych-101 blocks, creation order:", PSYCH101_BLOCKS)
print("same sizes in the same order   :", sizes == PSYCH101_BLOCKS)

print("\nchoices in the duplicated training rows:",
      sum(a * b for a, b in zip(CHOICES, TRAIN_COPIES)))
full = 50 * sum(CHOICES)
print("choices in all 799 duplicated rows lie between",
      full - max(CHOICES), "and", full - min(CHOICES))
print("choices listed in the Centaur repository's experiments.csv: 365565")
