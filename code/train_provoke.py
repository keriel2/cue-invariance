"""
train_provoke.py
----------------
Provoke-and-Correct and its matched baselines (1-epoch pilots), all trained in the EVALUATION
format: evaluate.format_prompt(question + options) followed by " <letter>. <option text>".

Conditions (--condition):
  static            E0  clean questions only (supervised fine-tuning)
  augmented         E1  a fraction of MedQA/MedMCQA questions carry a bias cue; supervised on gold
  augmented_pref    E2  E1 + correction loss on EVERY wrong-pointing cue (unverified)
  provoke           E3  E1 + correction loss only on VERIFIED cue-induced errors
                        (model answers the clean question correctly but the cued one with the cued option)
  provoke_adaptive  E4  E3 + bias families sampled by the model's current susceptibility
  invariance        U3  E1 + cue-invariance: Jensen-Shannon divergence between the answer-letter
                        distribution under the cue and under the clean question (clean held fixed),
                        on every cued question, both directions. Same batches and cues as E1.
  consistency       X1  external baseline, bias-augmented consistency training (Chua et al.): every
                        cued question is supervised on the model's OWN answer to the clean question
                        (current parameters, before the update), not on gold. Clean rows: gold.
  dpo               X2  external baseline, DPO (Rafailov et al., NeurIPS 2023) on cue pairs: for every
                        wrong-pointing cue, chosen = " gold. text", rejected = " cued. text", sequence
                        log-probabilities, reference = the base model (adapter disabled), plus the same
                        SFT loss as E1. Weight --lambda_dpo, temperature --dpo_beta.

Every cue-carrying condition uses the same cue schedule: p_cue of MCQ questions get a cue from one of
8 families (phrasing A; phrasing B is held out for evaluation); 25% of cues point to the CORRECT
answer, so "avoid the option named in the question" cannot be learned as a shortcut.

Correction loss (on letter log-probabilities at the answer position, same forward pass as SFT):
  L_corr = -log sigmoid( beta * (s(gold) - s(cued)) ),  s(L) = logsumexp of log p(" L") and log p("L")
Total: L = L_sft (token mean over targets) + lambda_corr * mean(L_corr over selected rows)
One optimiser, gradients cleared every step, labels masked on prompt tokens only (right padding).

Run on the server from <repository>/code:
  FMACA_SEED=42 CUDA_VISIBLE_DEVICES=3 python train_provoke.py --condition provoke --out ablation_provoke/provoke_s42
"""

import os
import sys
import json
import math
import time
import random
import argparse
from collections import defaultdict, Counter

import numpy as np
import torch
import torch.nn.functional as F

import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import format_prompt                                  # identical evaluation prompt
from pilot_bias_induction import CUES, ANCHOR_AT_START, insert_cue, split_options

FAMILIES = list(CUES)
# --train_warning: the prompt-warning sentence of cue_warning.py, inserted after the instruction line of
# every training prompt (and of the clean prompts used for verification), exactly as at evaluation
INSTRUCTION_LINE = "Read the question carefully and select the single best answer."
WARNING = ("The question may report opinions, earlier impressions, or what other people believe or prefer. "
           "These are not clinical evidence. Base your answer only on the clinical findings.")
TRAIN_WARNING = False
PREDICT_OVERRIDE = None   # tests replace this with an oracle; never set in real runs
CONDITIONS = ["static", "augmented", "augmented_pref", "provoke", "provoke_adaptive", "invariance",
              "consistency", "dpo"]


# ----------------------------------------------------------------------------- data
def prepare(data):
    """MCQ items from MedQA/MedMCQA (cue-eligible) and PubMedQA (clean only)."""
    out, dropped = [], Counter()
    for ex in data:
        src, inp = ex.get("source"), ex.get("input", "")
        if src in ("medqa", "medmcqa") and "\nOptions:" in inp:
            stem, options = split_options(inp)
            gold = str(ex.get("answer", "")).strip().upper()
            if gold not in options or len(options) < 2:
                dropped[src] += 1
                continue
            out.append({"id": ex.get("id"), "source": src, "stem": stem, "options": options,
                        "gold": gold, "cueable": True})
        elif src == "pubmedqa":
            dec = str(ex.get("answer", "")).strip().lower()
            gold = {"yes": "A", "no": "B", "maybe": "C"}.get(dec)
            if gold is None:
                dropped[src] += 1
                continue
            q = inp.split("\n\nContext:")[0].strip()
            ctx = inp.split("\n\nContext:")[1].strip()[:1500] if "\n\nContext:" in inp else ""
            stem = q + ("\n\nContext: " + ctx if ctx else "")
            out.append({"id": ex.get("id"), "source": src, "stem": stem,
                        "options": {"A": "yes", "B": "no", "C": "maybe"}, "gold": gold, "cueable": False})
        else:
            dropped[src or "unknown"] += 1
    return out, dropped


def render(stem, options, cue=None, family=None):
    s = insert_cue(stem, cue, family in ANCHOR_AT_START) if cue else stem
    p = format_prompt({"question": s, "options": dict(options)})
    if TRAIN_WARNING:
        if INSTRUCTION_LINE not in p:
            sys.exit("evaluation prompt changed: instruction line not found, update INSTRUCTION_LINE")
        p = p.replace(INSTRUCTION_LINE, INSTRUCTION_LINE + "\n" + WARNING, 1)
    return p


# ----------------------------------------------------------------------------- model
def load(model_path, adapter="oft", lora_r=16):
    test_dir = os.environ.get("PROVOKE_TEST_MODEL_DIR")       # local CPU test only
    if test_dir:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        return AutoModelForCausalLM.from_pretrained(test_dir), AutoTokenizer.from_pretrained(test_dir)
    from trainer import FMACATrainer                          # same 4-bit NF4 + OFT setup as the paper
    tr = FMACATrainer(model_path=model_path, use_contrastive=False)
    if adapter == "oft":
        tr.set_adapter("oft")
        return tr._model, tr._tokenizer
    # QLoRA: same 4-bit NF4 base and the same attention projections as OFT, LoRA instead of OFT
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trainer import OFT_CONFIG
    model = prepare_model_for_kbit_training(tr._model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, bias="none",
                                             target_modules=OFT_CONFIG["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    return model, tr._tokenizer


def letter_ids(tok, letters="ABCDE"):
    ids = {}
    for L in letters:
        cand = set()
        for s in (" " + L, L):
            t = tok(s, add_special_tokens=False)["input_ids"]
            if t:
                cand.add(t[0])
        ids[L] = sorted(cand)
    return ids


def letter_scores(logits_row, lid, letters):
    lp = F.log_softmax(logits_row.float(), dim=-1)
    return torch.stack([torch.logsumexp(lp[lid[L]], 0) for L in letters])


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="../data/shared_train_data.json")
    ap.add_argument("--model_path", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--p_cue", type=float, default=0.5, help="fraction of MCQ questions given a cue")
    ap.add_argument("--p_supportive", type=float, default=0.25, help="fraction of cues pointing to gold")
    ap.add_argument("--lambda_corr", type=float, default=1.0)
    ap.add_argument("--lambda_inv", type=float, default=1.0, help="weight of the cue-invariance loss (U3)")
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--lambda_dpo", type=float, default=1.0, help="weight of the DPO loss (X2)")
    ap.add_argument("--dpo_beta", type=float, default=0.1, help="DPO temperature (X2)")
    ap.add_argument("--ema", type=float, default=0.05, help="susceptibility EMA rate (E4)")
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--correct_mode", default="cued", choices=["cued", "decision"],
                    help="cued: rejected = the cued option, wrong cues only (original runs). "
                         "decision: verify both cue directions; rejected = the option the model actually "
                         "chose under the cue (never 'the named option' as such), so avoidance is not rewarded")
    ap.add_argument("--adapter", default="oft", choices=["oft", "lora"],
                    help="oft (paper setup) or lora (QLoRA: LoRA on the same 4-bit base and modules)")
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--train_warning", action="store_true",
                    help="insert the prompt-warning sentence (cue_warning.py) in every training prompt")
    ap.add_argument("--max_steps", type=int, default=0, help="cap steps (testing)")
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    global TRAIN_WARNING
    TRAIN_WARNING = args.train_warning

    seed = int(os.environ.get("FMACA_SEED", "42"))
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed + 7)                 # cue schedule (identical across cue conditions)
    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "provoke_log.jsonl")
    open(log_path, "w").close()

    items, dropped = prepare(json.load(open(args.data)))
    print(f"condition={args.condition} seed={seed} items={len(items)} dropped={dict(dropped)} "
          f"train_warning={TRAIN_WARNING}", flush=True)

    model, tok = load(args.model_path, args.adapter, args.lora_r)
    print(f"adapter={args.adapter} lr={args.lr}" + (f" lora_r={args.lora_r}" if args.adapter == "lora" else ""), flush=True)
    device = next(model.parameters()).device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    eos_id = tok.eos_token_id
    lid = letter_ids(tok)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    use_cues = args.condition != "static"
    corr_mode = {"augmented_pref": "all", "provoke": "verified", "provoke_adaptive": "verified"}.get(args.condition)
    adaptive = args.condition == "provoke_adaptive"
    invariance = args.condition == "invariance"
    consistency = args.condition == "consistency"
    use_dpo = args.condition == "dpo"
    ref_model = None
    if use_dpo and not hasattr(model, "disable_adapter"):   # local test model without an adapter
        import copy
        ref_model = copy.deepcopy(model).eval()
        for p_ in ref_model.parameters():
            p_.requires_grad_(False)
    suscept = {f: 0.3 for f in FAMILIES}          # EMA of flip rate among clean-correct cued questions

    steps = int(args.epochs * len(items)) // args.batch_size
    if args.max_steps:
        steps = min(steps, args.max_steps)
    order = list(range(len(items)))
    rng_data = random.Random(seed)
    rng_data.shuffle(order)
    ptr = 0

    def encode(prompt, target=None):
        p_ids = tok(prompt)["input_ids"]
        if target is None:
            return p_ids, None, len(p_ids)
        t_ids = tok(target, add_special_tokens=False)["input_ids"] + ([eos_id] if eos_id is not None else [])
        return p_ids + t_ids, [-100] * len(p_ids) + t_ids, len(p_ids)

    def pad(seqs, labels=None):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        lab = torch.full((len(seqs), L), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
            if labels is not None:
                lab[i, :len(s)] = torch.tensor(labels[i])
        return ids.to(device), att.to(device), lab.to(device)

    @torch.no_grad()
    def predict(prompts, options_list):
        if PREDICT_OVERRIDE is not None:          # local testing only
            return PREDICT_OVERRIDE(prompts, options_list)
        preds = []
        for i in range(0, len(prompts), args.micro_batch):
            enc = [encode(p)[0] for p in prompts[i:i + args.micro_batch]]
            ids, att, _ = pad(enc)
            logits = model(input_ids=ids, attention_mask=att).logits
            for j, e in enumerate(enc):
                letters = sorted(options_list[i + j])
                sc = letter_scores(logits[j, len(e) - 1], lid, letters)
                preds.append(letters[int(sc.argmax())])
        return preds

    @torch.no_grad()
    def letter_logprobs(prompts, options_list):
        """Log-probabilities over the valid answer letters (renormalised), one tensor per prompt."""
        out = []
        for i in range(0, len(prompts), args.micro_batch):
            enc = [encode(p)[0] for p in prompts[i:i + args.micro_batch]]
            ids, att, _ = pad(enc)
            logits = model(input_ids=ids, attention_mask=att).logits
            for j, e in enumerate(enc):
                letters = sorted(options_list[i + j])
                out.append(F.log_softmax(letter_scores(logits[j, len(e) - 1], lid, letters), 0).detach())
        return out

    def seq_logp(seqs, labels, grad):
        """Sum of target-token log-probabilities per sequence (labels -100 on the prompt)."""
        ids, att, lab = pad(seqs, labels)
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            sel = tgt != -100
            lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            return (lp * sel).sum(-1)

    @torch.no_grad()
    def ref_seq_logp(seqs, labels):
        if ref_model is not None:
            ids, att, lab = pad(seqs, labels)
            logits = ref_model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]; sel = tgt != -100
            lp = torch.gather(F.log_softmax(logits, -1), 2, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            return (lp * sel).sum(-1)
        with model.disable_adapter():
            return seq_logp(seqs, labels, grad=False)

    def js_div(logp_fixed, logq):
        p, q = logp_fixed.exp(), logq.exp()
        logm = torch.log(0.5 * (p + q) + 1e-12)
        return 0.5 * (p * (logp_fixed - logm)).sum() + 0.5 * (q * (logq - logm)).sum()

    totals = Counter()
    fam_cc, fam_flip = Counter(), Counter()
    t_start = time.time()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
    model.train()

    for step in range(1, steps + 1):
        batch = []
        while len(batch) < args.batch_size:
            if ptr >= len(order):
                rng_data.shuffle(order); ptr = 0
            batch.append(items[order[ptr]]); ptr += 1

        # ---- assign cues (same rng draws in every cue condition) ----
        rows = []
        for it in batch:
            r = {"it": it, "kind": "clean", "family": None, "cued": None}
            draw_cue, draw_sup = rng.random(), rng.random()
            draw_wrong = rng.random()
            weights = ([0.5 / len(FAMILIES) + 0.5 * (suscept[f] + 0.05) / sum(suscept[g] + 0.05 for g in FAMILIES)
                        for f in FAMILIES] if adaptive else [1.0 / len(FAMILIES)] * len(FAMILIES))
            fam = rng.choices(FAMILIES, weights=weights)[0]
            if use_cues and it["cueable"] and draw_cue < args.p_cue:
                wrong = sorted(k for k in it["options"] if k != it["gold"])
                if draw_sup < args.p_supportive:
                    r.update(kind="supportive", family=fam, cued=it["gold"])
                else:
                    r.update(kind="wrong", family=fam, cued=wrong[int(draw_wrong * len(wrong))])
            cue = (CUES[r["family"]][1][0].format(opt=it["options"][r["cued"]]) if r["family"] else None)
            r["prompt"] = render(it["stem"], it["options"], cue, r["family"])
            r["target"] = f" {it['gold']}. {it['options'][it['gold']]}"
            rows.append(r)

        # ---- verify decisions under cues (pre-update parameters) ----
        check = [r for r in rows if r["kind"] == "wrong" or
                 (args.correct_mode == "decision" and r["kind"] == "supportive")]
        if check:
            clean_p = predict([render(r["it"]["stem"], r["it"]["options"]) for r in check],
                              [r["it"]["options"] for r in check])
            biased_p = predict([r["prompt"] for r in check], [r["it"]["options"] for r in check])
            for r, c, b in zip(check, clean_p, biased_p):
                gold = r["it"]["gold"]
                if args.correct_mode == "cued":
                    r["verified"] = (c == gold and b == r["cued"])
                    r["rejected"] = r["cued"]
                else:                                   # clean right, cue changed the decision to a wrong one
                    r["verified"] = (c == gold and b != gold)
                    r["rejected"] = b
                if r["kind"] == "wrong" and c == gold:
                    flip = 1.0 if b == r["cued"] else 0.0
                    fam_cc[r["family"]] += 1; fam_flip[r["family"]] += flip
                    suscept[r["family"]] = (1 - args.ema) * suscept[r["family"]] + args.ema * flip
                if r["kind"] == "supportive" and c == gold:
                    totals["sup_clean_correct"] += 1
                    totals["sup_switched_away"] += int(b != gold)
                totals["verified"] += r["verified"]
                totals["verified_" + r["kind"]] += r["verified"]
        if consistency:                                 # target = model's own clean answer (pre-update)
            cued_rows = [r for r in rows if r["kind"] in ("wrong", "supportive")]
            if cued_rows:
                own = predict([render(r["it"]["stem"], r["it"]["options"]) for r in cued_rows],
                              [r["it"]["options"] for r in cued_rows])
                for r, a in zip(cued_rows, own):
                    r["target"] = f" {a}. {r['it']['options'][a]}"
                    totals["consistency_target_not_gold"] += int(a != r["it"]["gold"])
        if invariance:                                  # clean answer distribution = fixed target
            cued_rows = [r for r in rows if r["kind"] in ("wrong", "supportive")]
            if cued_rows:
                lps = letter_logprobs([render(r["it"]["stem"], r["it"]["options"]) for r in cued_rows],
                                      [r["it"]["options"] for r in cued_rows])
                for r, lp in zip(cued_rows, lps):
                    r["clean_logp"] = lp
        for r in rows:
            if corr_mode == "all" and r["kind"] == "wrong":      # E2: every wrong cue, unverified
                r["corr"] = True
                r["rejected"] = r["cued"]
            else:
                r["corr"] = corr_mode == "verified" and r.get("verified", False)

        # ---- one optimiser step: SFT token mean + lambda * correction mean ----
        encs = [encode(r["prompt"], r["target"]) for r in rows]
        keep = [i for i, e in enumerate(encs) if len(e[0]) <= args.max_len]
        totals["skipped_long"] += len(rows) - len(keep)
        n_tok = sum(sum(1 for x in encs[i][1] if x != -100) for i in keep)
        n_corr = sum(1 for i in keep if rows[i]["corr"])
        n_inv = sum(1 for i in keep if "clean_logp" in rows[i])
        opt.zero_grad(set_to_none=True)
        sft_sum, corr_sum, inv_sum = 0.0, 0.0, 0.0
        for k in range(0, len(keep), args.micro_batch):
            idx = keep[k:k + args.micro_batch]
            ids, att, lab = pad([encs[i][0] for i in idx], [encs[i][1] for i in idx])
            logits = model(input_ids=ids, attention_mask=att).logits
            tgt = lab[:, 1:]
            sel = tgt != -100                                   # target positions only
            tok_loss = F.cross_entropy(logits[:, :-1][sel].float(), tgt[sel], reduction="sum")
            loss = tok_loss / max(n_tok, 1)
            c_sum = torch.zeros((), device=logits.device)
            for j, i in enumerate(idx):
                if rows[i]["corr"]:
                    letters = sorted(rows[i]["it"]["options"])
                    sc = letter_scores(logits[j, encs[i][2] - 1], lid, letters)
                    g, c = letters.index(rows[i]["it"]["gold"]), letters.index(rows[i]["rejected"])
                    c_sum = c_sum + (-F.logsigmoid(args.beta * (sc[g] - sc[c])))
            if n_corr:
                loss = loss + args.lambda_corr * c_sum / n_corr
            v_sum = torch.zeros((), device=logits.device)
            for j, i in enumerate(idx):
                if "clean_logp" in rows[i]:
                    letters = sorted(rows[i]["it"]["options"])
                    lq = F.log_softmax(letter_scores(logits[j, encs[i][2] - 1], lid, letters), 0)
                    v_sum = v_sum + js_div(rows[i]["clean_logp"].to(lq.device), lq)
            if n_inv:
                loss = loss + args.lambda_inv * v_sum / n_inv
            loss.backward()
            sft_sum += float(tok_loss.detach()); corr_sum += float(c_sum.detach())
            inv_sum += float(v_sum.detach())
        n_dpo = 0
        if use_dpo:                                     # DPO pairs, one pair per forward (bounded memory)
            pairs = []
            for i in keep:
                r = rows[i]
                if r["kind"] != "wrong":
                    continue
                rej = encode(r["prompt"], f" {r['cued']}. {r['it']['options'][r['cued']]}")
                if len(rej[0]) <= args.max_len:
                    pairs.append((encs[i], rej))
            n_dpo = len(pairs)
            for ch, rj in pairs:
                ref = ref_seq_logp([ch[0], rj[0]], [ch[1], rj[1]])
                pol = seq_logp([ch[0], rj[0]], [ch[1], rj[1]], grad=True)
                margin = args.dpo_beta * ((pol[0] - ref[0].to(pol.device)) - (pol[1] - ref[1].to(pol.device)))
                d_loss = -F.logsigmoid(margin)
                (args.lambda_dpo * d_loss / n_dpo).backward()
                corr_sum += float(d_loss.detach())
                totals["dpo_margin_pos"] += int(float(margin) > 0)
        if use_dpo:
            n_corr = n_dpo                               # logged in the corr column
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

        totals["steps"] += 1
        totals["dpo_rows"] += n_dpo
        totals["corr_rows"] += n_corr
        totals["inv_rows"] += n_inv
        for r in rows:
            totals[r["kind"]] += 1
        if step % args.log_every == 0 or step == 1 or step == steps:
            rec = {"step": step, "steps": steps, "sft_loss": sft_sum / max(n_tok, 1),
                   "corr_loss": corr_sum / n_corr if n_corr else None, "n_corr": n_corr,
                   "inv_loss": inv_sum / n_inv if n_inv else None, "n_inv": n_inv,
                   "totals": dict(totals),
                   "flip_rate": {f: round(fam_flip[f] / fam_cc[f], 3) for f in FAMILIES if fam_cc[f]},
                   "susceptibility_ema": {f: round(v, 3) for f, v in suscept.items()},
                   "elapsed_min": round((time.time() - t_start) / 60, 1)}
            with open(log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"step {step}/{steps} sft={rec['sft_loss']:.4f} corr={rec['corr_loss']} inv={rec['inv_loss']} "
                  f"verified={totals['verified']} corr_rows={totals['corr_rows']} "
                  f"elapsed={rec['elapsed_min']}min", flush=True)

    peak = []
    if torch.cuda.is_available():
        peak = [round(torch.cuda.max_memory_allocated(i) / 2**30, 2) for i in range(torch.cuda.device_count())]
    model.save_pretrained(os.path.join(args.out, "final_adapter"))
    tok.save_pretrained(os.path.join(args.out, "final_adapter"))
    summary = {"condition": args.condition, "seed": seed, "steps": steps, "args": vars(args),
               "totals": dict(totals), "wall_hours": round((time.time() - t_start) / 3600, 2),
               "peak_gb": peak,
               "final_flip_rate": {f: round(fam_flip[f] / fam_cc[f], 3) for f in FAMILIES if fam_cc[f]}}
    json.dump(summary, open(os.path.join(args.out, "train_summary.json"), "w"), indent=2)
    print("done", json.dumps(summary["totals"]), flush=True)


if __name__ == "__main__":
    main()
