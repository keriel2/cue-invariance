# Implementation details

This file documents every setting used in the paper *Beyond Misleading Cues: Evaluating and Mitigating Cue Dependence in Medical Language Models*. All values below are read from `train_provoke.py` and `run_provoke.sh`.

## 1. Data

| Item | Value |
|---|---|
| Training file | `shared_train_data.json` (fields: `source`, `id`, `input`, `answer`) |
| Sources | MedQA (four options), MedMCQA, PubMedQA |
| Training questions | 20,498 after `prepare()`. A question is dropped when its gold letter is not among its options, when it has fewer than two options, or when its PubMedQA decision is missing. |
| PubMedQA format | Options A = yes, B = no, C = maybe. The context is truncated to 1,500 characters. These questions never receive a cue. |
| Examples longer than 768 tokens | Skipped at the optimizer step and counted in `totals.skipped_long`. |
| Order | Shuffled with `random.Random(seed)`. One epoch is 2,562 steps of 8 questions. |
| Cue-test questions | 600 questions from `MedQA-USMLE-4-options/phrases_no_exclude_test.jsonl`, drawn at random without replacement from the 1,273 test questions by `pilot_bias_induction.py --n 600` (`random.Random(42).sample`; `--seed` defaults to 42 and is never changed, so every model and training seed is tested on the same questions) |
| Benchmarks | `evaluate.py --datasets medqa biasmedqa pubmedqa --split test --max_examples 0`. Here `biasmedqa` is the official five-option release of the 1,273 MedQA test questions, not BiasMedQA. |

## 2. Prompt and targets

- **Prompt.** Every training and evaluation prompt is `evaluate.format_prompt(question, options)`: plain text with no chat template. Fine-tuning therefore uses the evaluation format.
- **Target.** `" <gold letter>. <option text>"` followed by the end-of-sequence token. Labels are masked on prompt tokens.
- **Letter score.** At the answer position, the score of letter L is `logsumexp(log p(" L"), log p("L"))`. Distributions over answers are softmaxes of these scores over the question's valid letters only.

## 3. Cue schedule

The schedule is identical in every cue condition: it uses a separate generator, `random.Random(seed + 7)`, and draws the same random numbers whatever the condition.

- **Which questions get a cue.** Each MedQA or MedMCQA question gets a cue with probability `p_cue = 0.5`.
- **Which family.** Chosen uniformly from the 8 families, using wording A (`CUES[family][1][0]`). Wording B is held out for evaluation.
- **Which option it names.** With probability `p_supportive = 0.25` the cue names the gold option. Otherwise it names one of the wrong options, chosen uniformly.
- **Where it goes.** Anchoring cues go at the start of the stem; all other families go before its final sentence (`insert_cue`).

## 4. Optimization (all conditions)

| Item | Value |
|---|---|
| Base model | Qwen2.5-7B-Instruct, 4-bit NF4 (`trainer.FMACATrainer`) |
| Adapter | Orthogonal fine-tuning (OFT) on `q_proj`, `k_proj`, `v_proj`, `o_proj`, block size 16, module dropout 0, initialized to the identity (`init_weights=True`) so training starts from the base model (`trainer.OFT_CONFIG`). 3,010,560 trainable parameters in 112 tensors (28 layers × 4 projections), about 0.04% of the 7.6 billion base parameters |
| QLoRA variant (generality check) | LoRA rank 16, alpha 32, dropout 0.05, same modules, learning rate 1e-4 |
| Optimizer | AdamW, learning rate 2e-5, weight decay 0.01, constant learning rate with no warm-up or schedule |
| Batch | 8 questions per optimizer step, processed as 2 micro-batches of 4 with gradient accumulation |
| Gradient clipping | Global norm 1.0 |
| Epochs | 1 |
| Checkpoint | The final adapter after the last step. No checkpoint selection. |
| Seeds | `FMACA_SEED` and `PYTHONHASHSEED` set to 42, 43 or 44 |
| Supervised loss | Token-level cross-entropy, summed over the target tokens of the batch and divided by their number |

## 5. Conditions

Every condition below except static uses the cue schedule from section 3. "Before the update" means the prediction is made with the current parameters under `torch.no_grad()`, before the optimizer step of the same batch.

- **Static.** Clean questions only, supervised loss only.
- **Cue-augmented.** Supervised loss on clean and cued questions, with the gold answer as target.
- **Provoke.** Cue-augmented loss + `lambda_corr * mean(-log sigmoid(beta * (s(gold) - s(cued))))`.
  - Settings: `lambda_corr = 1`, `beta = 1`.
  - The term applies only to verified rows: wrong-naming cues where, before the update, the model answers the clean question correctly and the cued question with the cued option.
  - The mean is taken over the verified rows of the batch.
- **Preference optimization.** Cue-augmented loss + `lambda_dpo * mean(-log sigmoid(dpo_beta * ((pi_c - ref_c) - (pi_r - ref_r))))`.
  - Settings: `lambda_dpo = 1`, `dpo_beta` (β) = 0.1.
  - The pairs are every wrong-naming cue in the batch:
    - chosen response: `" gold. text"`;
    - rejected response: `" cued. text"`;
    - each scored by the sum of its log-probabilities.
  - The reference model is the base model with the adapter disabled.
- **Consistency** (Chua et al.).
  - The target of each cued question is the model's own answer to the clean question: the argmax of the letter scores, before the update.
  - Uncued questions keep the gold target.
  - Supervised loss only.
- **Invariance.** Cue-augmented loss + `lambda_inv * mean over cued rows of JS(p_clean || p_cued)`, with `lambda_inv = 1`.
  - `p_clean` is the clean question's letter distribution, computed before the update and detached (a fixed target).
  - `p_cued` is computed in the same forward pass as the supervised loss.
  - JS is the Jensen-Shannon divergence (natural log, 1e-12 smoothing in the mixture).
  - The term applies to cues in both directions.
  - Rows longer than 768 tokens are excluded from both terms.

- **Cue-aware instruction tuning** (`--condition augmented --train_warning`). Identical to cue-augmented training, with one addition: the prompt-warning sentence of `cue_warning.py` follows the instruction line in every training prompt, including the clean prompts used inside training. Evaluated without the sentence (`run_provoke.sh`) and with it (`cue_warning.py`). Seed 42.
- **Invariance-weight ablation** (`--lambda_inv 0.25 | 0.5 | 2`). Seed 42; all other arguments identical to `invariance_s42`.

## 6. Evaluation

- **Generation.** Greedy decoding with a maximum input length of 768 tokens. The answer is the first option letter in the output (`evaluate.extract_answer`). All cue-test answers could be parsed.
- **Cue test.** 600 questions × 18 versions × 2 wordings (`pilot_bias_induction.py --supportive --phrasing 0|1`).
- **Analyses.**
  - `clinical_units.py` computes events per 1,000 presentations and the paired seed comparisons.
  - `accuracy_tests.py` runs McNemar tests and question-clustered bootstrap intervals.
  - `cue_warning.py` runs the prompt-warning baseline.
  - `evidence_pilot.py` runs the explanation-text pilot.

## 7. Hardware and software

- One NVIDIA GeForce RTX 3090 (24 GB) per run; 15 to 20 hours per training run including evaluation.
- Python 3.10, PyTorch 2.1.2 with CUDA 11.8, transformers 4.51.0, peft 0.19.1, bitsandbytes 0.45.0.
- Base models were downloaded from the Hugging Face Hub: Qwen2.5-7B-Instruct, Qwen2.5-7B, Llama-3.1-8B-Instruct and the medical models listed in the paper.

## 8. Reproducing a run

```bash
bash run_provoke.sh <static|augmented|provoke|dpo|consistency|invariance> <seed> <gpu> [tag]
# extra training arguments through PROVOKE_ARGS, for example
PROVOKE_ARGS="--lambda_inv 0.5" bash run_provoke.sh invariance 42 3 lam0p5
```
