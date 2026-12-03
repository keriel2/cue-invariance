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
  train_provoke.py        all six conditions (--condition static|augmented|provoke|dpo|consistency|invariance)
  run_provoke.sh          train one condition and seed, then run the benchmarks and both cue-test wordings
  pilot_bias_induction.py cue templates (CUES) and cue-test construction
  evaluate.py             prompt format, answer extraction, benchmark evaluation
  trainer.py              4-bit base model and adapter setup
analysis/                 scripts that produce the tables and figures
results/
  cue_test/               questions and their 18 versions, wordings A and B
  runs/                   predictions, benchmark results and training arguments, one file per run
  evidence_pilot/         explanation-text pilot items and predictions
IMPLEMENTATION.md         every setting used in the paper
```

## Reproducing

```bash
# train and evaluate one condition (one 24 GB GPU, 15 to 20 hours)
bash code/run_provoke.sh invariance 42 0

# events per 1,000 cued presentations, invariance against cue-augmented training, three seeds
# (run folders as written by run_provoke.sh)
python3 analysis/clinical_units.py --wording B --wrong-key cued \
    augmented=ablation_provoke/augmented_s42,ablation_provoke/augmented_s43,ablation_provoke/augmented_s44 \
    invariance=ablation_provoke/invariance_s42,ablation_provoke/invariance_s43,ablation_provoke/invariance_s44
```

The files in `results/runs` hold the same per-question predictions in compact form: `pred_A` and `pred_B` map each question id to its answers for the 18 versions, and `cue_test/` holds the version texts. Paths in the scripts point to the original server and must be adapted. Data come from the public releases of MedQA, MedMCQA and PubMedQA. No patient data are used.

## Citation

To be added on publication.

## License

Code: MIT. Results files: CC BY 4.0.
