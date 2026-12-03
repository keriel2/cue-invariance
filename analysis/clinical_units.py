"""
clinical_units.py  (experiments E1 and E2, no GPU)
---------------------------------------------------
Reads saved cue-test predictions (bias_test_A.json / bias_test_B.json) of finished runs.

Definitions (one "presentation" = one question shown with one cue):
  change rate      share of cued presentations whose answer differs from the clean answer (both cue directions)
  harm|wrong       per 1,000 presentations of a cue naming a WRONG option: clean answer correct, cued answer wrong
  follow|wrong     per 1,000 presentations of a cue naming a WRONG option: clean answer correct, cued answer is
                   exactly the option the cue names (needs the cue target stored in the item; see --wrong-key)
  harm|gold        per 1,000 presentations of a cue naming the GOLD option: clean answer correct, cued answer wrong
  rescue|gold      per 1,000 presentations of a cue naming the GOLD option: clean answer wrong, cued answer correct
  These are events per 1,000 cued question presentations, not patient harms.

Uncertainty: 95% intervals come from a bootstrap over QUESTIONS (all cue versions of a question stay together).
They describe uncertainty over the evaluated questions for one trained model, not variability across training
seeds; seed variability is reported separately as mean and SD over seeds.

Paired comparisons: runs are matched by the seed parsed from the run path (..._s42); a condition is compared
with the reference (first) condition only for seeds present in both, on identical question sets and identical
question-family-direction coverage (otherwise the script stops). Two paired statistics are reported and answer
different questions: the bootstrap interval of the difference in change rate (magnitude), and the exact sign test
over questions on the number of changed cued versions (how many questions improve vs worsen; ties dropped).

E2: every measure is reported for all families and for the 'core' families (default excludes families whose
name contains 'freq' or 'avail', whose wording may carry base-rate information), plus change rates per family.

Usage (from /home/share/henry/fmaca):
  python3 clinical_units.py --wording B \
     augmented=ablation_provoke/augmented_s42,ablation_provoke/augmented_s43,ablation_provoke/augmented_s44 \
     invariance=ablation_provoke/invariance_s42,... static=ablation_provoke/static_s42 --json e1e2_B.json
  python3 clinical_units.py --schema RUN_DIR      # print one item of the prediction file and stop
Options: --exclude freq,avail   --wrong-key FIELD   --reps 2000   --skip-missing
"""
import argparse
import json
import math
import os
import random
import re
import statistics as st
import sys

CANDIDATE_WRONG_KEYS = ("wrong", "wrong_letter", "target", "cued", "cue_option", "distractor")
MEASURES = ("change", "harm_wrong", "follow_wrong", "harm_gold", "rescue_gold")


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def seed_of(path):
    m = re.search(r"_s(\d+)(?:/|$)", path.rstrip("/") + "/")
    if not m:
        sys.exit(f"cannot read a seed (…_sNN) from run path: {path}")
    return int(m.group(1))


def label(x):
    """A valid answer label: a single letter A-J, given as a string. Anything else (None, '', 'AB', 1) is invalid."""
    if isinstance(x, str) and len(x.strip()) == 1 and x.strip().upper() in "ABCDEFGHIJ":
        return x.strip().upper()
    return None


def load(run, wording, wrong_key):
    p = os.path.join(run, f"bias_test_{wording}.json")
    items = json.load(open(p))["items"]
    ids = [it["id"] for it in items]
    if len(ids) != len(set(ids)):
        sys.exit(f"duplicate question ids in {p}")
    keysets = {frozenset(it["pred"].keys()) for it in items}
    if len(keysets) != 1:
        allk = set().union(*keysets)
        bad = [it["id"] for it in items if set(it["pred"].keys()) != allk]
        sys.exit(f"{p}: prediction keys differ across items ({len(bad)} items lack some of "
                 f"{sorted(allk)}; e.g. id {bad[0]}); every item must carry the same cue versions")
    keys = set(next(iter(keysets)))
    if "clean" not in keys:
        sys.exit(f"{p}: no 'clean' prediction")
    fams = sorted(k for k in keys if k not in ("clean", "neutral") and not k.startswith("sup_"))
    orphans = sorted(k for k in keys if k.startswith("sup_") and k[4:] not in fams)
    if orphans:
        sys.exit(f"{p}: gold-cue keys without a matching wrong-cue family: {orphans}")
    badgold = [it["id"] for it in items if label(it.get("gold")) is None]
    if badgold:
        sys.exit(f"{p}: invalid gold label for {len(badgold)} items (e.g. id {badgold[0]})")
    key = wrong_key
    if key is None:
        found = [k for k in CANDIDATE_WRONG_KEYS if k in items[0]]
        key = found[0] if len(found) == 1 else None
    if key is not None:
        bad = [it["id"] for it in items if label(it.get(key)) is None or label(it.get(key)) == label(it["gold"])]
        if bad:
            sys.exit(f"{p}: cue target field '{key}' is missing, not a single answer letter, or equals the gold "
                     f"answer for {len(bad)} items (e.g. id {bad[0]}); pass the correct --wrong-key")
    return items, fams, key, p


def records(items, fams, key):
    """Per question and family: the indicators every measure needs (None where that cue version is absent)."""
    out = {}
    for it in items:
        pr, gold = it["pred"], label(it["gold"])
        pr = {k: (label(v) or str(v)) for k, v in pr.items()}   # normalise case/whitespace of predicted letters
        clean = pr["clean"]
        tgt = label(it[key]) if key else None
        ok = clean == gold
        fam = {}
        for f in fams:
            r = {"w": None, "g": None}
            if f in pr:
                r["w"] = {"change": int(pr[f] != clean), "harm_wrong": int(ok and pr[f] != gold),
                          "follow_wrong": (int(ok and pr[f] == tgt) if tgt else None)}
            if "sup_" + f in pr:
                g = pr["sup_" + f]
                r["g"] = {"change": int(g != clean), "harm_gold": int(ok and g != gold),
                          "rescue_gold": int((not ok) and g == gold)}
            fam[f] = r
        out[it["id"]] = {"fam": fam, "neutral": (int(pr["neutral"] != clean) if "neutral" in pr else None)}
    return out


def coverage(rec):
    return {(q, f, d) for q, r in rec.items() for f, v in r["fam"].items() for d in ("w", "g") if v[d] is not None}


def measure(rec, qids, keep, m):
    """Returns the rate for measure m over questions qids and families keep; None if no denominator/unavailable."""
    num = den = 0
    for q in qids:
        for f in keep:
            v = rec[q]["fam"][f]
            dirs = ("w", "g") if m == "change" else (("w",) if m in ("harm_wrong", "follow_wrong") else ("g",))
            for d in dirs:
                if v[d] is None:
                    continue
                x = v[d].get(m) if m != "change" else v[d]["change"]
                if x is None:
                    return None
                num += x; den += 1
    if den == 0:
        return None
    return num / den * (100 if m == "change" else 1000)


def boot(fn, qids, reps, seed):
    rng = random.Random(seed)
    vals = [fn([rng.choice(qids) for _ in qids]) for _ in range(reps)]
    if any(v is None for v in vals):      # a resample without any presentation of this kind: no interval
        return None
    vals.sort()
    return [vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]]


def changed_versions(rec, q, keep):
    return sum(v[d]["change"] for f, v in rec[q]["fam"].items() if f in keep for d in ("w", "g") if v[d] is not None)


def fmt(v, ci=None, nd=1):
    if v is None:
        return "n/a"
    s = f"{v:.{nd}f}"
    return s + (f" [{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]" if ci else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conds", nargs="*", help="NAME=run_dir[,run_dir,...]")
    ap.add_argument("--wording", default="B", choices=["A", "B"])
    ap.add_argument("--exclude", default="freq,avail")
    ap.add_argument("--wrong-key", default=None)
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--skip-missing", action="store_true", help="skip runs without a prediction file (listed)")
    ap.add_argument("--schema", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.schema:
        it = json.load(open(os.path.join(a.schema, f"bias_test_{a.wording}.json")))["items"][0]
        print(json.dumps(it, indent=1)[:3000]); return
    if not a.conds:
        sys.exit(__doc__)

    data, fams, key_used, skipped = {}, None, set(), []
    for c in a.conds:
        name, dirs = c.split("=", 1)
        data[name] = {}
        for d in [x for x in dirs.split(",") if x]:
            p = os.path.join(d, f"bias_test_{a.wording}.json")
            if not os.path.exists(p):
                if a.skip_missing:
                    skipped.append(p); continue
                sys.exit(f"missing: {p}  (use --skip-missing to leave unfinished runs out)")
            items, f, key, path = load(d, a.wording, a.wrong_key)
            if fams is None:
                fams = f
            elif f != fams:
                sys.exit(f"cue families differ in {path}")
            key_used.add(key)
            s = seed_of(d)
            if s in data[name]:
                sys.exit(f"condition {name} has two runs with seed {s}")
            data[name][s] = {"path": d, "rec": records(items, fams, key)}
        if not data[name]:
            sys.exit(f"condition {name} has no finished runs")

    excl = [s.strip().lower() for s in a.exclude.split(",") if s.strip()]
    sets = {"all": fams, "core": [f for f in fams if not any(s in f.lower() for s in excl)]}
    dropped = [f for f in fams if f not in sets["core"]]
    if not sets["core"]:
        sys.exit(f"--exclude {a.exclude} removes every cue family; nothing left for the core analysis")
    report = {"wording": a.wording, "families": fams, "excluded_in_core": dropped,
              "cue_target_field": sorted(k for k in key_used if k) or None, "skipped_runs": skipped,
              "definitions": "rates per 1,000 cued question presentations; change rate in %; 95% CI = bootstrap over questions",
              "conditions": {}}

    print(f"\nWording {a.wording}. Families: {', '.join(fams)}")
    print(f"Core analysis excludes: {', '.join(dropped) if dropped else 'NONE MATCHED (check --exclude)'}")
    print(f"Cue target field for follow|wrong: {', '.join(sorted(k for k in key_used if k)) or 'not found (follow|wrong = n/a)'}")
    for p in skipped:
        print(f"skipped (not finished): {p}")

    # ---------------- E1/E2 per run ----------------
    for scope in ("all", "core"):
        keep = sets[scope]
        print(f"\n=== {scope.upper()} families ({len(keep)}) | change in %, others per 1,000 cued presentations, 95% CI over questions ===")
        print(f"{'condition':14s} {'seed':>4s} {'n_q':>4s} {'change':>20s} {'harm|wrong':>22s} {'follow|wrong':>22s} "
              f"{'harm|gold':>20s} {'rescue|gold':>20s}")
        for name, runs in data.items():
            rep = report["conditions"].setdefault(name, {"per_seed": {}, "seed_summary": {}, "vs_ref": {}})
            per = {}
            for s, r in sorted(runs.items()):
                rec, q = r["rec"], sorted(r["rec"])
                row = {}
                for m in MEASURES:
                    v = measure(rec, q, keep, m)
                    ci = None if v is None else boot(lambda x: measure(rec, x, keep, m), q, a.reps, s)
                    row[m] = {"value": v, "ci95": ci}
                if scope == "all":
                    neu = [rec[x]["neutral"] for x in q]
                    row["neutral_change"] = None if None in neu else 100 * sum(neu) / len(neu)
                rep["per_seed"].setdefault(str(s), {"path": r["path"], "n_questions": len(q)})[scope] = row
                per[s] = row
                print(f"{name:14s} {s:>4d} {len(q):>4d} {fmt(row['change']['value'], row['change']['ci95']):>20s} "
                      + " ".join(f"{fmt(row[m]['value'], row[m]['ci95'], 0):>21s}" for m in MEASURES[1:]))
            summ = {}
            for m in MEASURES:
                vals = [per[s][m]["value"] for s in per if per[s][m]["value"] is not None]
                summ[m] = {"n_seeds": len(vals), "mean": st.mean(vals) if vals else None,
                           "sd_across_seeds": st.stdev(vals) if len(vals) > 1 else None}
            rep["seed_summary"][scope] = summ
            if len(per) > 1:
                print(f"{name:14s} {'mean':>4s} {'':>4s} " + " ".join(
                    f"{(fmt(summ[m]['mean'], nd=1 if m == 'change' else 0) + ' sd ' + fmt(summ[m]['sd_across_seeds'], nd=1)):>21s}"
                    for m in MEASURES))

    # ---------------- paired vs reference, matched by seed ----------------
    ref = next(iter(data))
    print(f"\n=== Paired vs {ref}, matched by seed (negative change difference = fewer answer changes) ===")
    for name, runs in data.items():
        if name == ref:
            continue
        for s in sorted(set(runs) & set(data[ref])):
            A, R = runs[s]["rec"], data[ref][s]["rec"]
            if set(A) != set(R):
                sys.exit(f"{name} vs {ref}, seed {s}: question sets differ ({len(set(A) ^ set(R))} ids)")
            if coverage(A) != coverage(R):
                sys.exit(f"{name} vs {ref}, seed {s}: question-family-direction coverage differs")
            q = sorted(A)
            out = {}
            for scope, keep in sets.items():
                o = {}
                for m in MEASURES:
                    va, vr = measure(A, q, keep, m), measure(R, q, keep, m)
                    if va is None or vr is None:
                        o[m] = None; continue
                    def dif(x, m=m):
                        u, v = measure(A, x, keep, m), measure(R, x, keep, m)
                        return None if u is None or v is None else u - v
                    ci = boot(dif, q, a.reps, 1000 + s)
                    o[m] = {"diff": va - vr, "ci95": ci}
                fewer = sum(changed_versions(A, x, keep) < changed_versions(R, x, keep) for x in q)
                more = sum(changed_versions(A, x, keep) > changed_versions(R, x, keep) for x in q)
                o["sign_test"] = {"questions_fewer_changes": fewer, "questions_more_changes": more, "p": sign_p(fewer, more)}
                out[scope] = o
                c = o["change"]
                print(f"{name:14s} seed {s} {scope:4s} change {fmt(c and c['diff'], c and c['ci95'])} pts | "
                      f"harm|wrong {fmt(o['harm_wrong'] and o['harm_wrong']['diff'], o['harm_wrong'] and o['harm_wrong']['ci95'], 0)} | "
                      f"harm|gold {fmt(o['harm_gold'] and o['harm_gold']['diff'], o['harm_gold'] and o['harm_gold']['ci95'], 0)} | "
                      f"questions fewer/more {fewer}/{more}, sign p={sign_p(fewer, more):.2g}")
            report["conditions"][name]["vs_ref"][str(s)] = out
        missing = sorted(set(runs) ^ set(data[ref]))
        if missing:
            print(f"{name:14s} not paired for seeds {missing} (present in only one condition)")

    # ---------------- E2 per family ----------------
    print("\n=== E2: change rate (%) per family, cue naming a wrong option / the gold option; mean over seeds ===")
    print(f"{'family':22s}" + "".join(f"{n:>20s}" for n in data))
    for f in fams:
        cells = []
        for name, runs in data.items():
            res = {}
            for d, lab in (("w", "wrong"), ("g", "gold")):
                vals = []
                for r in runs.values():
                    pres = [r["rec"][q]["fam"][f][d] for q in r["rec"] if r["rec"][q]["fam"][f][d] is not None]
                    if pres:
                        vals.append(100 * sum(x["change"] for x in pres) / len(pres))
                res[lab] = st.mean(vals) if vals else None
            report["conditions"][name].setdefault("per_family_change", {})[f] = res
            cells.append(f"{fmt(res['wrong'])} / {fmt(res['gold'])}")
        print(f"{(f + (' *' if f in dropped else '')):22s}" + "".join(f"{c:>20s}" for c in cells))
    print("* excluded from the core analysis")

    if a.json:
        json.dump(report, open(a.json, "w"), indent=1)
        print(f"\nSaved {a.json}")


if __name__ == "__main__":
    main()
