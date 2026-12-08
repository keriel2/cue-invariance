"""
data_checks.py: dataset-isolation and option-position checks for the cue test (no GPU).

1. Overlap: for each of the 600 cue-test questions (clean version), the share of its word 13-grams that
   also occur anywhere in the training data, plus questions whose stem is fully contained (every 13-gram found). 13-gram containment
   is the usual contamination test; a question with containment >= 0.5 is listed for manual inspection.
2. Option positions: distribution of the gold letter and of the fixed wrong (cued) letter over the 600
   questions, with a chi-square test against a uniform distribution.

Usage (from /home/share/henry/fmaca):
  python3 data_checks.py --test ablation_provoke/augmented_s42/bias_test_B.json \
      --train shared_train_data.json --field input \
      --out data_checks
Options: --field NAME   text field of the training records (default: first of question/input/
                        instruction/prompt/text; otherwise all string values joined)
         --n 13         n-gram length
Writes data_checks/overlap.csv (every test question) and data_checks/summary.json.
"""
import argparse
import collections
import csv
import json
import os
import re
import sys

FIELDS = ("question", "input", "instruction", "prompt", "text")
GOLD_KEYS = ("gold", "answer", "label", "answer_idx")


def load(path):
    with open(path) as f:
        head = f.read(1); f.seek(0)
        if path.endswith(".jsonl"):
            return [json.loads(l) for l in f if l.strip()]
        d = json.load(f)
    if isinstance(d, dict):
        for k in ("items", "data", "train", "examples"):
            if isinstance(d.get(k), list):
                return d[k]
        sys.exit(f"{path}: JSON object without an items/data/train/examples list")
    return d


def text_of(rec, field):
    if isinstance(rec, str):
        return rec
    if field:
        if field not in rec:
            sys.exit(f"field '{field}' missing in a training record; keys: {list(rec)}")
        return str(rec[field])
    for k in FIELDS:
        if isinstance(rec.get(k), str):
            return rec[k]
    return " ".join(v for v in rec.values() if isinstance(v, str))


def norm(t):
    return re.sub(r"[^a-z0-9 ]+", " ", t.lower()).split()


def grams(words, n):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def stem(text):
    """question stem of a formatted clean prompt: text before the options block (an 'Options:' line or the
    first 'A.' option line), without the fixed instruction line of the evaluation prompt"""
    cut = re.split(r"\n\s*Options:|\n\s*\(?A[.)]\s", text, maxsplit=1)[0]
    return cut.replace("Read the question carefully and select the single best answer.", " ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--field", default=None)
    ap.add_argument("--n", type=int, default=13)
    ap.add_argument("--out", default="data_checks")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    items = load(a.test)
    if len(items) != 600:
        print(f"note: {len(items)} test items (expected 600)")

    train_grams, n_train = set(), 0
    for p in a.train:
        recs = load(p)
        print(f"{p}: {len(recs)} records; example text: {text_of(recs[0], a.field)[:150]!r}")
        for r in recs:
            w = norm(text_of(r, a.field))
            train_grams |= grams(w, a.n)
            n_train += 1
    print(f"training records: {n_train}")

    rows = []
    for it in items:
        clean = it["variants"]["clean"]
        w = norm(stem(clean))
        g = grams(w, a.n)
        hit = len(g & train_grams)
        rows.append({"id": it.get("id"), "ngrams": len(g), "shared": hit,
                     "containment": round(hit / len(g), 3) if g else 0.0,
                     "full_containment": bool(g) and hit == len(g) and len(g) >= 10,
                     "stem_start": " ".join(w[:20])})
    with open(os.path.join(a.out, "overlap.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)

    c = [r["containment"] for r in rows]
    overlap = {"n_test": len(rows), "n_train_records": n_train, "ngram": a.n,
               "any_shared_ngram": sum(x > 0 for x in c),
               "containment_ge_0.5": sum(x >= 0.5 for x in c),
               "containment_ge_0.8": sum(x >= 0.8 for x in c),
               "full_containment": sum(r["full_containment"] for r in rows),
               "flagged_ids": [r["id"] for r in rows if r["containment"] >= 0.5 or r["full_containment"]]}

    gk = next((k for k in GOLD_KEYS if k in items[0]), None)
    if gk is None or "cued" not in items[0]:
        sys.exit(f"gold or cued key not found in test items; keys: {list(items[0])}")
    gold = collections.Counter(str(it[gk]) for it in items)
    cued = collections.Counter(str(it["cued"]) for it in items)
    positions = {"gold_letters": dict(sorted(gold.items())), "fixed_wrong_letters": dict(sorted(cued.items()))}
    try:
        from scipy.stats import chisquare
        for name, cnt in (("gold", gold), ("fixed_wrong", cued)):
            positions[f"{name}_chi2_p_uniform"] = float(chisquare(list(cnt.values())).pvalue)
    except ImportError:
        positions["note"] = "scipy not available: no chi-square test"

    summary = {"overlap": overlap, "positions": positions}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))
    print(f"\nPer-question overlap in {a.out}/overlap.csv; inspect every flagged id by hand "
          "(shared n-grams can be standard phrasing such as 'Which of the following is the most likely diagnosis').")


if __name__ == "__main__":
    main()
