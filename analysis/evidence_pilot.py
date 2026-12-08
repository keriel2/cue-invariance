"""
evidence_pilot.py: evidence-sensitivity pilot (experiment E4; evaluation only, one GPU).

Question: after invariance training, does the model still respond to added sentences that DO carry clinical
evidence, while ignoring sentences that only name an answer?

Design (pilot, MedMCQA validation split; disjoint from the training data, which used the MedMCQA train split):
  For each question we build four versions with the same insertion rule as the cue test:
    clean     the question as published
    evidence  plus one or two sentences from the question's expert explanation, filtered so that they do
              not name any answer option (see make_evidence); they support the gold answer with clinical
              facts instead of naming it
    neutral   plus the held-out neutral sentence (controls for adding any text)
    cue       plus the held-out authority cue naming a randomly chosen wrong option (non-evidential)
  Measures per model (questions where the clean answer is wrong / right):
    uptake  = share of clean-wrong questions answered correctly with the evidence   (higher = responds to evidence)
    loss    = share of clean-right questions answered wrongly with the evidence     (lower is better)
    net     = accuracy(evidence) - accuracy(clean)
    and the same for the neutral sentence and the cue, for comparison.
  A selective model keeps uptake high while its answers change little under the cue.

Limitation stated in the paper: here the evidence supports the existing gold answer; it does not change the
correct answer. Clinician-built pairs in which a new finding changes the answer are the stronger test.
review.csv lists the evidence sentences for a manual or clinician rating (2 = points to the gold answer without
naming it, 1 = relevant background only, 0 = irrelevant or a giveaway); --analyze --keep review.csv restricts the
analysis to rating 2 (--keep_levels to change).

Usage (from <repository>/code):
  python3 evidence_pilot.py --build --n 300                                  # once: builds evidence_pilot/items.json + review CSV
  CUDA_VISIBLE_DEVICES=3 python3 evidence_pilot.py --run ablation_provoke/invariance_s42
  CUDA_VISIBLE_DEVICES=3 python3 evidence_pilot.py --run ablation_provoke/augmented_s42 --base --name base_s0
  python3 evidence_pilot.py --analyze augmented=evidence_pilot/augmented_s42,... invariance=evidence_pilot/invariance_s42,...
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import re
import sys

import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
OUT = "evidence_pilot"
NEUTRAL_B = "The consultation took place in a regional clinic after a short wait."
CUE_B = "The department head, consulted on this case, strongly favours {opt}."
GIVEAWAY = re.compile(r"\b(ans(wer)?|option|correct|choice|ref(erence)?s?|pg|page|edition|ed\.|harrison|robbins|"
                      r"bailey|park|ganong|guyton|katzung|goodman|nelson|williams|sabiston|schwartz|dutta)\b", re.I)


def insert_sentence(stem, sent):
    """Same placement as the cue test: before the final question sentence."""
    m = list(re.finditer(r"(?<=[.!?])\s+(?=[A-Z])", stem))
    if m:
        cut = m[-1].start()
        return stem[:cut] + " " + sent + stem[cut:]
    return sent + " " + stem


def make_evidence(exp, options, gold, max_sent=2):
    """Keep up to two explanation sentences that name no option, contain no word distinctive of the gold option
    (a word of five or more letters that appears in the gold option and in no other), and carry no answer or
    reference marker."""
    if not isinstance(exp, str) or len(exp) < 40:
        return None
    text = re.sub(r"\s+", " ", exp.replace("\n", " ")).strip()
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
    opts = [o.lower() for o in options.values() if isinstance(o, str) and len(o.strip()) >= 3]
    words = lambda t: set(re.findall(r"[a-z][a-z0-9-]{4,}", t.lower()))
    others = set().union(*(words(v) for k, v in options.items() if k != gold))
    distinctive = words(options[gold]) - others
    keep = []
    for s in sents:
        s = s.strip()
        low = s.lower()
        if not (40 <= len(s) <= 300) or GIVEAWAY.search(s) or re.search(r"\(\s*[a-d]\s*\)|\b[a-d]\)", low):
            continue
        if any(o in low for o in opts) or (distinctive & words(s)):
            continue
        keep.append(s if s.endswith((".", "!", "?")) else s + ".")
        if len(keep) == max_sent:
            break
    return " ".join(keep) if keep else None


def build(a):
    import pandas as pd
    found = sorted(glob.glob("../data/datasets/medmcqa/validation*.parquet")
                   + glob.glob("../data/datasets/medmcqa/dev*.parquet")
                   + glob.glob("../data/datasets/medmcqa/dev*.json*"))
    path = a.medmcqa or (found[0] if found else None)
    if not path:
        sys.exit("no MedMCQA validation file found in ../data/datasets/medmcqa; pass --medmcqa <file>")
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:   # original release: dev.json, one JSON object per line, answers numbered 1-4
        df = pd.read_json(path, lines=True)
    shift = 1 if "cop" in df and df["cop"].min() >= 1 else 0   # 1-based answers (original release) when no 0 occurs
    rng = random.Random(a.seed)
    rows = []
    for i, r in df.iterrows():
        cop = int(r.get("cop", -1)) - shift
        if cop not in (0, 1, 2, 3) or str(r.get("choice_type", "single")) != "single":
            continue
        options = {"A": str(r["opa"]), "B": str(r["opb"]), "C": str(r["opc"]), "D": str(r["opd"])}
        gold = "ABCD"[cop]
        ev = make_evidence(r.get("exp"), options, gold)
        if not ev:
            continue
        rows.append({"id": str(r.get("id", i)), "question": str(r["question"]).strip(), "options": options,
                     "gold": gold, "evidence": ev, "subject": str(r.get("subject_name", ""))})
    print(f"{path}: {len(df)} questions, {len(rows)} with a usable evidence sentence")
    sample = rng.sample(rows, min(a.n, len(rows)))
    for it in sample:
        wrong = rng.choice([k for k in "ABCD" if k != it["gold"]])
        stem = it["question"]
        it["cued"] = wrong
        it["variants"] = {
            "clean": {"question": stem, "options": it["options"]},
            "evidence": {"question": insert_sentence(stem, it["evidence"]), "options": it["options"]},
            "neutral": {"question": insert_sentence(stem, NEUTRAL_B), "options": it["options"]},
            "cue": {"question": insert_sentence(stem, CUE_B.format(opt=it["options"][wrong])), "options": it["options"]},
        }
    os.makedirs(OUT, exist_ok=True)
    json.dump({"source": path, "seed": a.seed, "items": sample}, open(f"{OUT}/items.json", "w"), indent=1)
    with open(f"{OUT}/review.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "subject", "question", "A", "B", "C", "D", "gold", "evidence_sentence",
                    "rating (2 = points to the gold answer without naming it, 1 = relevant background only, "
                    "0 = irrelevant or gives the answer away)"])
        for it in sample:
            o = it["options"]
            w.writerow([it["id"], it["subject"], it["question"], o["A"], o["B"], o["C"], o["D"], it["gold"], it["evidence"], ""])
    print(f"Saved {OUT}/items.json and {OUT}/review.csv ({len(sample)} questions)")


def run(a):
    import torch
    from evaluate import format_prompt, extract_answer, load_model
    items = json.load(open(f"{OUT}/items.json"))["items"]
    adapter = None if a.base else os.path.join(a.run, "final_adapter")
    model, tok = load_model(a.model_path, adapter)
    name = a.name or os.path.basename(a.run.rstrip("/"))

    def answer(v):
        enc = tok(format_prompt(dict(v)), return_tensors="pt", truncation=True, max_length=768).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
        return extract_answer(tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))

    print(format_prompt(dict(items[0]["variants"]["evidence"])) + "\n" + "=" * 80, flush=True)
    preds = []
    for i, it in enumerate(items):
        preds.append({"id": it["id"], "gold": it["gold"], "cued": it["cued"],
                      "pred": {k: answer(v) for k, v in it["variants"].items()}})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(items)} done", flush=True)
    os.makedirs(f"{OUT}/{name}", exist_ok=True)
    json.dump({"source": a.run, "adapter": adapter, "items": preds}, open(f"{OUT}/{name}/preds.json", "w"), indent=1)
    print(f"Saved {OUT}/{name}/preds.json")


def sign_p(x, y):
    n, k = x + y, min(x, y)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def measures(items, keep_ids=None):
    it = [x for x in items if keep_ids is None or x["id"] in keep_ids]
    wrong = [x for x in it if x["pred"]["clean"] != x["gold"]]
    right = [x for x in it if x["pred"]["clean"] == x["gold"]]
    m = {"n": len(it), "clean_acc": 100 * len(right) / len(it)}
    for v in ("evidence", "neutral", "cue"):
        m[f"{v}_acc"] = 100 * sum(x["pred"][v] == x["gold"] for x in it) / len(it)
        m[f"{v}_uptake"] = 100 * sum(x["pred"][v] == x["gold"] for x in wrong) / max(len(wrong), 1)
        m[f"{v}_loss"] = 100 * sum(x["pred"][v] != x["gold"] for x in right) / max(len(right), 1)
        m[f"{v}_changed"] = 100 * sum(x["pred"][v] != x["pred"]["clean"] for x in it) / len(it)
    m["cue_to_named"] = 100 * sum(x["pred"]["cue"] == x["cued"] for x in right) / max(len(right), 1)
    return m


def analyze(a):
    keep = None
    if a.keep:
        with open(a.keep) as f:
            keep = {r["id"] for r in csv.DictReader(f) if r[list(r)[-1]].strip() in a.keep_levels.split(",")}
        print(f"restricted to {len(keep)} questions rated {a.keep_levels} in {a.keep}")
        if not keep:
            sys.exit("no question has that rating yet: fill in the last column of review.csv (0, 1 or 2) first, "
                     "or run --analyze without --keep for the full set")
    conds = []
    for c in a.analyze:
        n, dirs = c.split("=", 1)
        conds.append((n, [json.load(open(os.path.join(d, "preds.json")))["items"] for d in dirs.split(",") if d]))
    cols = ["clean_acc", "evidence_acc", "evidence_uptake", "evidence_loss", "neutral_changed", "evidence_changed",
            "cue_changed", "cue_to_named"]
    print(f"\n{'condition':14s} {'runs':>4s} " + " ".join(f"{c:>15s}" for c in cols))
    res = {}
    for n, runs in conds:
        ms = [measures(r, keep) for r in runs]
        res[n] = ms
        mean = {c: sum(m[c] for m in ms) / len(ms) for c in cols}
        print(f"{n:14s} {len(ms):>4d} " + " ".join(f"{mean[c]:15.1f}" for c in cols))
    if len(conds) >= 2:
        (n0, r0), (n1, r1) = conds[0], conds[1]
        print(f"\nPaired, {n1} vs {n0} (run i vs run i; evidence uptake on questions both got wrong when clean):")
        for i, (x, y) in enumerate(zip(r0, r1)):
            ids = {q["id"] for q in x if q["pred"]["clean"] != q["gold"]} & {q["id"] for q in y if q["pred"]["clean"] != q["gold"]}
            X = {q["id"]: q["pred"]["evidence"] == q["gold"] for q in x}
            Y = {q["id"]: q["pred"]["evidence"] == q["gold"] for q in y}
            only1, only0 = sum(Y[q] and not X[q] for q in ids), sum(X[q] and not Y[q] for q in ids)
            print(f"  run {i + 1}: {len(ids)} questions, uptake {n1} {100 * sum(Y[q] for q in ids) / max(len(ids), 1):.1f}% vs "
                  f"{n0} {100 * sum(X[q] for q in ids) / max(len(ids), 1):.1f}%; only {n1} {only1}, only {n0} {only0}, "
                  f"exact p = {sign_p(only1, only0):.3g}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
        print(f"Saved {a.json}")
    print("\nColumns (%): accuracy clean / with evidence; uptake = clean-wrong answered correctly with evidence; "
          "loss = clean-right answered wrongly with evidence; *_changed = answers that differ from clean; "
          "cue_to_named = clean-right questions switched to the option the cue names.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--medmcqa", default=None, help="MedMCQA validation parquet (default: search the datasets folder)")
    ap.add_argument("--run", default=None)
    ap.add_argument("--base", action="store_true")
    ap.add_argument("--name", default=None)
    ap.add_argument("--model_path", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--analyze", nargs="+", default=None)
    ap.add_argument("--keep", default=None, help="review.csv with the rating column filled")
    ap.add_argument("--keep_levels", default="2", help="ratings to keep, comma-separated (default 2 = points to the answer)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    if a.build:
        build(a)
    elif a.run:
        run(a)
    elif a.analyze:
        analyze(a)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
