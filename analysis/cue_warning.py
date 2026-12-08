"""
cue_warning.py: prompt-warning baseline for the cue test (experiment E3; evaluation only, one GPU).

Re-answers the saved cue test of a run (its bias_test_B.json: 600 questions x 18 versions, unchanged) with
one extra instruction in the evaluation prompt telling the model that suggestions and opinions in the
question are not clinical evidence. Everything else is identical to the original cue test: the same
format_prompt / extract_answer from evaluate.py, greedy decoding, 5 new tokens, max length 768.
The output has the same format as bias_test_B.json, so clinical_units.py and cue_invariance.py read it
unchanged; it is written to  ablation_provoke_warning/<condition>_s<seed>/bias_test_B.json.

Usage (from <repository>/code):
  CUDA_VISIBLE_DEVICES=3 python3 cue_warning.py --run ablation_provoke/invariance_s42
  CUDA_VISIBLE_DEVICES=3 python3 cue_warning.py --run ablation_provoke/augmented_s42 --no_warning   # control: must
        reproduce the original predictions exactly; run this once before trusting the warning results
  untrained model: --run ablation_provoke/augmented_s42 --base --name base_s0
        (uses that run's questions and cue versions, but no adapter)
"""
import argparse
import json
import os
import sys

import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

INSTRUCTION_LINE = "Read the question carefully and select the single best answer."
WARNING = ("The question may report opinions, earlier impressions, or what other people believe or prefer. "
           "These are not clinical evidence. Base your answer only on the clinical findings.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder with bias_test_<wording>.json and final_adapter")
    ap.add_argument("--wording", default="B", choices=["A", "B"])
    ap.add_argument("--base", action="store_true", help="evaluate the base model without the run's adapter")
    ap.add_argument("--name", default=None, help="output folder name (default: the run's folder name)")
    ap.add_argument("--no_warning", action="store_true", help="control run without the warning")
    ap.add_argument("--model_path", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out_root", default="ablation_provoke_warning")
    a = ap.parse_args()

    src = json.load(open(os.path.join(a.run, f"bias_test_{a.wording}.json")))
    items = src["items"]
    name = a.name or os.path.basename(a.run.rstrip("/"))
    out_dir = os.path.join(a.out_root + ("_control" if a.no_warning else ""), name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"bias_test_{a.wording}.json")

    import torch
    from evaluate import format_prompt, extract_answer, load_model

    probe = format_prompt({"input": items[0]["variants"]["clean"]})
    if INSTRUCTION_LINE not in probe:
        sys.exit("evaluation prompt changed: instruction line not found, update INSTRUCTION_LINE")
    adapter = None if a.base else os.path.join(a.run, "final_adapter")
    model, tok = load_model(a.model_path, adapter)

    def prompt(text):
        p = format_prompt({"input": text})
        return p if a.no_warning else p.replace(INSTRUCTION_LINE, INSTRUCTION_LINE + "\n" + WARNING, 1)

    def answer(text):
        enc = tok(prompt(text), return_tensors="pt", truncation=True, max_length=768).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=5, do_sample=False, pad_token_id=tok.pad_token_id)
        return extract_answer(tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))

    print("example prompt:\n" + prompt(items[0]["variants"]["clean"]) + "\n" + "=" * 80, flush=True)
    new_items = []
    for i, it in enumerate(items):
        new_items.append({k: v for k, v in it.items() if k != "pred"} | {"pred": {k: answer(v) for k, v in it["variants"].items()}})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(items)} done", flush=True)

    same = sum(1 for o, n in zip(items, new_items) for k in o.get("pred", {}) if o["pred"][k] == n["pred"][k])
    total = sum(len(o.get("pred", {})) for o in items)
    summary = {"source": a.run, "adapter": adapter, "warning": None if a.no_warning else WARNING,
               "agreement_with_original_predictions": same / total if total else None}
    json.dump({"summary": summary, "items": new_items}, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}")
    if total:
        print(f"Predictions identical to the original cue test: {same}/{total} = {100 * same / total:.1f}%"
              + ("  (control run: should be 100% unless the server's decoding is non-deterministic)" if a.no_warning else ""))


if __name__ == "__main__":
    main()
