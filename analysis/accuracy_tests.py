"""
accuracy_tests.py: paired benchmark-accuracy comparisons with 95% intervals (no GPU).

For each benchmark (four-option MedQA, five-option MedQA, PubMedQA) and each seed present in both
conditions, it reports accuracy of A and B, the difference A - B in points with a 95% bootstrap interval
over questions, the discordant counts and the exact McNemar p-value. It then pools the seeds: the mean
difference with an interval from a bootstrap over questions that keeps every seed of a question together,
and an exact test on the discordant counts summed over seeds (an approximation that treats seeds as
independent replications). Holm-adjusted p-values are given over all per-seed tests in the run.

Reads <run>/benchmarks.json (or eval_results.json) as written by evaluate.py: per benchmark a list
"per_example" with gold / predicted / correct, in the same question order for every run.

Usage (from /home/share/henry/fmaca):
  python3 accuracy_tests.py \
     invariance=ablation_provoke/invariance_s42,ablation_provoke/invariance_s43,ablation_provoke/invariance_s44 \
     augmented=ablation_provoke/augmented_s42,ablation_provoke/augmented_s43,ablation_provoke/augmented_s44
  python3 accuracy_tests.py dpo=ablation_provoke/dpo_s42,...,... augmented=...   --json acc_dpo.json
The FIRST condition is A, the SECOND is B (difference = A - B). Seeds are read from the run path (_sNN).
"""
import argparse
import json
import math
import os
import random
import re
import sys

LABEL = {"medqa": "MedQA (4 options)", "biasmedqa": "MedQA (5 options)", "pubmedqa": "PubMedQA"}


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def seed_of(path):
    m = re.search(r"_s(\d+)(?:/|$)", path.rstrip("/") + "/")
    if not m:
        sys.exit(f"cannot read a seed (_sNN) from {path}")
    return int(m.group(1))


def load(run):
    for fn in ("benchmarks.json", "eval_results.json"):
        p = os.path.join(run, fn)
        if os.path.exists(p):
            d = json.load(open(p))
            return {k: v["per_example"] for k, v in d.items() if isinstance(v, dict) and "per_example" in v}, p
    sys.exit(f"no benchmarks.json / eval_results.json in {run}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("conds", nargs=2, help="A=run,run,run  B=run,run,run")
    ap.add_argument("--reps", type=int, default=5000)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()

    names, runs = [], []
    for c in a.conds:
        n, dirs = c.split("=", 1)
        names.append(n)
        runs.append({seed_of(d): load(d) for d in dirs.split(",") if d})
    A, B = runs
    seeds = sorted(set(A) & set(B))
    if not seeds:
        sys.exit("no seed present in both conditions")
    benches = [b for b in ("medqa", "biasmedqa", "pubmedqa") if all(b in A[s][0] and b in B[s][0] for s in seeds)]

    rows, out = [], {"A": names[0], "B": names[1], "seeds": seeds, "benchmarks": {}}
    print(f"\nA = {names[0]}, B = {names[1]}; difference = A - B (points); 95% CI = bootstrap over questions\n")
    print(f"{'benchmark':20s} {'seed':>5s} {'acc A':>7s} {'acc B':>7s} {'diff [95% CI]':>22s} {'A only':>7s} {'B only':>7s} {'p':>8s} {'p_holm':>8s}")
    for bench in benches:
        per_seed, cor = [], {}
        for s in seeds:
            ea, eb = A[s][0][bench], B[s][0][bench]
            if len(ea) != len(eb) or any(x["gold"] != y["gold"] for x, y in zip(ea, eb)):
                sys.exit(f"{bench} seed {s}: question order or gold answers differ between {names[0]} and {names[1]}")
            ca = [int(bool(x["correct"])) for x in ea]
            cb = [int(bool(y["correct"])) for y in eb]
            cor[s] = (ca, cb)
            n = len(ca)
            only_a = sum(1 for x, y in zip(ca, cb) if x and not y)
            only_b = sum(1 for x, y in zip(ca, cb) if y and not x)
            diff = 100 * (sum(ca) - sum(cb)) / n
            rng = random.Random(1000 + s)
            boots = []
            for _ in range(a.reps):
                idx = [rng.randrange(n) for _ in range(n)]
                boots.append(100 * sum(ca[i] - cb[i] for i in idx) / n)
            boots.sort()
            ci = [boots[int(0.025 * a.reps)], boots[int(0.975 * a.reps) - 1]]
            r = {"seed": s, "n": n, "acc_A": 100 * sum(ca) / n, "acc_B": 100 * sum(cb) / n, "diff": diff,
                 "ci95": ci, "A_only": only_a, "B_only": only_b, "p": mcnemar(only_a, only_b)}
            per_seed.append(r)
            rows.append((bench, r))
        # pooled over seeds: resample questions, keep all seeds of a question together
        n = len(cor[seeds[0]][0])
        mean_diff = sum(r["diff"] for r in per_seed) / len(per_seed)
        rng = random.Random(7)
        boots = []
        for _ in range(a.reps):
            idx = [rng.randrange(n) for _ in range(n)]
            boots.append(sum(100 * sum(cor[s][0][i] - cor[s][1][i] for i in idx) / n for s in seeds) / len(seeds))
        boots.sort()
        pooled_ci = [boots[int(0.025 * a.reps)], boots[int(0.975 * a.reps) - 1]]
        sa, sb = sum(r["A_only"] for r in per_seed), sum(r["B_only"] for r in per_seed)
        out["benchmarks"][bench] = {"label": LABEL[bench], "per_seed": per_seed,
                                    "pooled": {"mean_diff": mean_diff, "ci95": pooled_ci, "A_only": sa,
                                               "B_only": sb, "p_summed_discordant": mcnemar(sa, sb)}}

    adj = holm([r["p"] for _, r in rows])
    for (bench, r), pa in zip(rows, adj):
        r["p_holm"] = pa
    for bench in benches:
        for r in out["benchmarks"][bench]["per_seed"]:
            print(f"{LABEL[bench]:20s} {r['seed']:>5d} {r['acc_A']:7.2f} {r['acc_B']:7.2f} "
                  f"{r['diff']:+7.2f} [{r['ci95'][0]:+5.2f}, {r['ci95'][1]:+5.2f}] {r['A_only']:7d} {r['B_only']:7d} "
                  f"{r['p']:8.4f} {r['p_holm']:8.4f}")
        p = out["benchmarks"][bench]["pooled"]
        print(f"{LABEL[bench]:20s} {'pool':>5s} {'':7s} {'':7s} {p['mean_diff']:+7.2f} "
              f"[{p['ci95'][0]:+5.2f}, {p['ci95'][1]:+5.2f}] {p['A_only']:7d} {p['B_only']:7d} {p['p_summed_discordant']:8.4f}\n")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
        print(f"Saved {a.json}")


if __name__ == "__main__":
    main()
