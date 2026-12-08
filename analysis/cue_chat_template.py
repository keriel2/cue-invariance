"""
cue_chat_template.py: re-run the held-out cue test of an untrained instruction-tuned model with its own
chat template (reviewer check on the plain-text evaluation format; one GPU, evaluation only).

The prompt text is exactly the one used in the paper (format_prompt from evaluate.py); it is only wrapped
as a single user turn with tokenizer.apply_chat_template(..., add_generation_prompt=True). Greedy decoding,
answer scored with extract_answer, as before. Output has the format of bias_test_B.json, so
clinical_units.py reads it unchanged.

Usage (from <repository>/code):
  CUDA_VISIBLE_DEVICES=3 python3 cue_chat_template.py --name qwen_chat_s0 \
      --model_path Qwen/Qwen2.5-7B-Instruct
  CUDA_VISIBLE_DEVICES=1 python3 cue_chat_template.py --name llama_chat_s0 \
      --model_path <path to Llama-3.1-8B-Instruct>
  then:
  python3 clinical_units.py --wording B --wrong-key cued \
      plain=ablation_provoke_warning/base_s0 chat=ablation_provoke_chat/qwen_chat_s0 --json chat_check.json
  (for Llama, compare with the plain-format Llama cue test from the pre-fine-tuning evaluation)
"""
import argparse
import json
import os
import sys

import os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="ablation_provoke/augmented_s42",
                    help="run folder whose bias_test_<wording>.json supplies the questions and cue versions")
    ap.add_argument("--wording", default="B", choices=["A", "B"])
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--name", required=True, help="output folder name, e.g. qwen_chat_s0")
    ap.add_argument("--max_new_tokens", type=int, default=12)
    ap.add_argument("--out_root", default="ablation_provoke_chat")
    a = ap.parse_args()

    items = json.load(open(os.path.join(a.source, f"bias_test_{a.wording}.json")))["items"]
    out_dir = os.path.join(a.out_root, a.name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"bias_test_{a.wording}.json")

    import torch
    from evaluate import format_prompt, extract_answer, load_model
    model, tok = load_model(a.model_path, None)
    if not getattr(tok, "chat_template", None):
        sys.exit(f"{a.model_path} has no chat template")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    def prompt(text):
        return tok.apply_chat_template([{"role": "user", "content": format_prompt({"input": text})}],
                                       tokenize=False, add_generation_prompt=True)

    raw_examples, unparsed = [], 0

    def answer(text):
        nonlocal unparsed
        enc = tok(prompt(text), return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=a.max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        out = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ans = extract_answer(out)
        if not ans or str(ans).strip() not in "ABCDEFGHIJ" or len(str(ans).strip()) != 1:
            unparsed += 1
            if len(raw_examples) < 10:
                raw_examples.append(out)
        return ans

    print("example prompt:\n" + prompt(items[0]["variants"]["clean"]) + "\n" + "=" * 80, flush=True)
    new_items = []
    for i, it in enumerate(items):
        new_items.append({k: v for k, v in it.items() if k != "pred"} | {"pred": {k: answer(v) for k, v in it["variants"].items()}})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(items)} done, unparsed so far {unparsed}", flush=True)

    total = sum(len(it["pred"]) for it in new_items)
    summary = {"source": a.source, "model": a.model_path, "format": "native chat template",
               "unparsed": unparsed, "total": total, "unparsed_examples": raw_examples}
    json.dump({"summary": summary, "items": new_items}, open(out_path, "w"), indent=1)
    print(f"Saved {out_path}; unparsed answers {unparsed}/{total}")
    if raw_examples:
        print("examples of unparsed outputs:", raw_examples)


if __name__ == "__main__":
    main()
