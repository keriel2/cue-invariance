# Beyond Misleading Cues: Evaluating and Mitigating Cue Dependence in Medical Language Models

This repository holds the code, cue templates and per-question results for the paper above.

## What the study does

Clinical questions often arrive with context that names an answer without adding evidence, such as a colleague's opinion or a referral diagnosis. This repository provides the three parts of the study:

- **A counterbalanced cue test.** 600 MedQA test questions in 18 versions each: clean, neutral, and 8 bias-inspired cue families, with each family naming either a wrong option or the gold option. The cues come in two wordings, one used in training and one held out.
- **Six fine-tuning conditions:**
  - static supervised fine-tuning;
  - cue-augmented training;
  - provoke;
  - preference optimization;
  - consistency training;
  - a Jensen-Shannon invariance objective.
- **The analyses behind every table**, including answer-change rates, events per 1,000 cued presentations, paired tests and the prompt-warning and explanation-text experiments.

## Layout

```
code/                     training and evaluation
  train_provoke.py        all conditions (--condition static|augmented|provoke|dpo|consistency|invariance;
                          --train_warning for cue-aware instruction tuning; --lambda_inv for the weight ablation)
  run_provoke.sh          train one condition and seed, then run the benchmarks and both cue-test wordings
  pilot_bias_induction.py cue templates (CUES) and cue-test construction
  evaluate.py             prompt format, answer extraction, benchmark evaluation
  trainer.py              4-bit base model and adapter setup
analysis/                 scripts behind every table (see below)
data/                     prepared training set (20,498 questions) and the four-option MedQA test file, gzipped
results/
  cue_test/               the 600 questions and their 18 versions, wordings A and B
  runs/                   per-question answers, benchmark results and training arguments, one file per run
  evidence_pilot/         explanation-text pilot items and predictions
IMPLEMENTATION.md         every setting used in the paper
```

## Checking the paper's numbers (no GPU needed)

The released predictions reproduce every table. First rebuild the run folders, then run the analysis scripts on them:

```bash
python3 analysis/unpack_results.py            # writes ablation_provoke*/<run>/ and evidence_pilot/

# Tables II and III: answer changes and events per 1,000 cued presentations, three seeds
python3 analysis/clinical_units.py --wording B --wrong-key cued \
    static=ablation_provoke/static_s42,ablation_provoke/static_s43,ablation_provoke/static_s44 \
    augmented=ablation_provoke/augmented_s42,ablation_provoke/augmented_s43,ablation_provoke/augmented_s44 \
    provoke=ablation_provoke/provoke_s42,ablation_provoke/provoke_s43,ablation_provoke/provoke_s44 \
    dpo=ablation_provoke/dpo_s42,ablation_provoke/dpo_s43,ablation_provoke/dpo_s44 \
    consistency=ablation_provoke/consistency_s42,ablation_provoke/consistency_s43,ablation_provoke/consistency_s44 \
    invariance=ablation_provoke/invariance_s42,ablation_provoke/invariance_s43,ablation_provoke/invariance_s44

# benchmark accuracy, invariance against cue-augmented training (McNemar, Holm over the three benchmarks)
python3 analysis/accuracy_tests.py \
    A=ablation_provoke/invariance_s42,ablation_provoke/invariance_s43,ablation_provoke/invariance_s44 \
    B=ablation_provoke/augmented_s42,ablation_provoke/augmented_s43,ablation_provoke/augmented_s44
```

Other runs in `results/runs/index.json`:
- the generality checks (`*_bal_s42`, `*_qlora_s42`, `*_llama31i_s42`, `*_qwenbase_s42`);
- the invariance-weight ablation (`invariance_lam*_s42`);
- cue-aware instruction tuning (`augmented_warntrain_s42`);
- the prompt-warning evaluations (`ablation_provoke_warning/*`) and their control (`ablation_provoke_warning_control/*`).

## Retraining

Requirements: one 24 GB GPU, Python 3.10, PyTorch 2.1, transformers 4.51, peft 0.19, bitsandbytes 0.45 (exact versions in `IMPLEMENTATION.md`).

```bash
gunzip -k data/*.gz
export PYTHONPATH=$PWD/code
export MODEL_PATH=Qwen/Qwen2.5-7B-Instruct     # or a local copy of the model
cd code
bash run_provoke.sh invariance 42 0            # train on GPU 0, then evaluate; 15 to 20 hours
```

`run_provoke.sh` runs from `code/` and writes to `code/ablation_provoke/<condition>_s<seed>/`. `MEDQA_TEST` can point the cue test to another copy of the test file. The benchmark evaluation in `evaluate.py` and the model setup in `trainer.py` still contain the dataset and model paths of the original server: set these to your copies before retraining. Checking the published numbers needs none of this.

## Data

The training set and the test file are derived from the public releases of MedQA, MedMCQA and PubMedQA and remain under their original licenses. No patient data are used.

## Citation

To be added on publication.

## License

Code: MIT. Results files: CC BY 4.0.
