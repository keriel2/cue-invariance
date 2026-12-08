"""
unpack_results.py: rebuild the original run folders from the compact files in results/, so the analysis
scripts reproduce the paper's tables without any GPU or model.

For every results/runs/<run>.json.gz it writes, under --out (default: the repository root):
  <original run path>/bias_test_A.json, bias_test_B.json   (cue-test versions + that run's answers)
  <original run path>/benchmarks.json, train_summary.json
and, for the explanation-text pilot, evidence_pilot/items.json and evidence_pilot/<run>/preds.json.

Usage (from the repository root):
  python3 analysis/unpack_results.py
  python3 analysis/clinical_units.py --wording B --wrong-key cued \
      augmented=ablation_provoke/augmented_s42,ablation_provoke/augmented_s43,ablation_provoke/augmented_s44 \
      invariance=ablation_provoke/invariance_s42,ablation_provoke/invariance_s43,ablation_provoke/invariance_s44
"""
import argparse
import glob
import gzip
import json
import os
import sys


def load_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=".")
    a = ap.parse_args()

    versions = {}
    for w in ("A", "B"):
        p = os.path.join(a.results, "cue_test", f"cue_test_{w}.json.gz")
        if os.path.isfile(p):
            versions[w] = {str(it.get("id")): it for it in load_gz(p)}
    if not versions:
        sys.exit(f"no cue_test files under {a.results}/cue_test")

    runs = sorted(glob.glob(os.path.join(a.results, "runs", "*.json.gz")))
    for p in runs:
        d = load_gz(p)
        out_dir = os.path.join(a.out, d["run"])
        os.makedirs(out_dir, exist_ok=True)
        for w in ("A", "B"):
            preds = d.get(f"pred_{w}")
            if preds is None:
                continue
            missing = set(preds) - set(versions[w])
            if missing:
                sys.exit(f"{p}: {len(missing)} question ids not in cue_test_{w}")
            items = [dict(versions[w][qid], pred=pr) for qid, pr in preds.items()]
            json.dump({"items": items}, open(os.path.join(out_dir, f"bias_test_{w}.json"), "w"))
        for key in ("benchmarks", "train_summary"):
            if key in d:
                json.dump(d[key], open(os.path.join(out_dir, key + ".json"), "w"))
    print(f"rebuilt {len(runs)} run folders under {os.path.abspath(a.out)}")

    ev = os.path.join(a.results, "evidence_pilot")
    if os.path.isdir(ev):
        os.makedirs(os.path.join(a.out, "evidence_pilot"), exist_ok=True)
        n = 0
        for p in sorted(glob.glob(os.path.join(ev, "*.json.gz"))):
            name = os.path.basename(p)[:-len(".json.gz")]
            if name == "items":
                json.dump(load_gz(p), open(os.path.join(a.out, "evidence_pilot", "items.json"), "w"))
            else:
                os.makedirs(os.path.join(a.out, "evidence_pilot", name), exist_ok=True)
                json.dump(load_gz(p), open(os.path.join(a.out, "evidence_pilot", name, "preds.json"), "w"))
                n += 1
        print(f"rebuilt evidence pilot: items and {n} prediction files")


if __name__ == "__main__":
    main()
