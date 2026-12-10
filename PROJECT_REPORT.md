# CALM-Delib: Project Report

## 1. Overview

CALM-Delib is a runnable research prototype investigating calibrated confidence and selective control in multi-agent mathematical reasoning. It combines multiple reasoning agents with PERSIST, REFINE, and CONCEDE strategies and controller actions intended to decide whether to CONTINUE, VERIFY, or STOP.

The project implements single-agent, fixed-deliberation, heuristic-controller, and learned-controller modes. It also includes confidence calibration, evaluation metrics, component ablations, plotting utilities, and automated tests.

This work is inspired by the supplied CALM-Delib research guide and related work on multi-agent deliberation. It should not be described as an exact reproduction of MPDF or SoftRankPO.

## 2. Experimental setup

Experiments were executed on the PARAM RUDRA GPU environment using the Hugging Face backend.

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-3B-Instruct` |
| Backend | Hugging Face (`hf`) |
| Main datasets | GSM8K and MATH |
| Main seeds | 42, 43, 44 |
| Calibration examples | 100 |
| Controller training examples | 10 |
| Main evaluation examples | 4 per seed; 12 per dataset and mode |
| Ablation dataset | GSM8K |
| Ablation evaluation | 3 per seed; 9 per variant |
| Calibration parameter | T = 2.4380 |

The workflow used offline Hugging Face mode and cached model assets. The end-of-day workflow was executed through the existing Slurm GPU allocation 124776 using `run_eod_fast.sh`.

## 3. Main benchmark results

The main evaluation compares four modes: single-agent, fixed multi-agent deliberation, heuristic control, and learned control.

### GSM8K

- Single-agent accuracy: 66.67% ± 11.79%.
- Fixed-mode accuracy: 33.33% ± 11.79%.
- Heuristic-mode accuracy: 33.33% ± 11.79%.
- Learned-mode accuracy: 66.67% ± 11.79%.

The learned mode matched the observed single-agent accuracy while using approximately 666.8 average tokens, compared with 1,755.5 for fixed mode and 1,736.4 for heuristic mode.

### MATH

All four modes recorded 8.33% ± 11.79% accuracy in this small evaluation. The learned mode used approximately 718.3 average tokens, compared with 2,153.3 for both fixed and heuristic modes. Its observed ECE was also lower than the fixed and heuristic modes.

The complete main table, including average rounds, VERIFY calls, ECE, and Brier score, is maintained in `outputs/summaries/tables_hf.md` and in the README benchmark section.

## 4. Ablation study

The GSM8K ablation experiment evaluated seven variants over three seeds and three examples per seed (nine examples per variant).

The full learned-controller variant recorded 77.78% ± 15.71% accuracy and 660.1 ± 38.5 average tokens. The full heuristic variant recorded 33.33% ± 27.22% accuracy and 1,666.8 ± 364.7 average tokens.

Removing calibration, disagreement, budget-state, VERIFY, and confidence components produced the results shown in the generated ablation table. Several feature-removal variants matched the full heuristic variant's observed metrics. No VERIFY calls were recorded in the reported runs.

These observations must be interpreted cautiously. The ablation sample is small, and the absence of VERIFY calls means this experiment does not establish the value of the VERIFY action. The ablation evaluation also uses a different sample size from the main benchmark; its accuracy values should not be directly compared with the main benchmark.

## 5. Figures and artifacts

The generated figures are:

- `figures/fig1_architecture.png` — architecture overview.
- `figures/fig2_dataset_accuracy.png` — dataset accuracy comparison.
- `figures/fig3_tokens_and_rounds.png` — token and round comparison.
- `figures/fig4_accuracy_vs_tokens.png` — accuracy/token trade-off.
- `figures/fig5_ablation_study.png` — ablation comparison.
- `figures/fig6_reliability_diagram.png` — reliability diagram.

Machine-readable summaries are stored in `outputs/summaries/`, including the aggregated main results, per-seed results, ablation results, and calibration parameter.

## 6. Limitations

1. The main evaluation contains only 12 examples per dataset and mode.
2. Each ablation variant is evaluated on only nine examples.
3. Controller training uses only 10 examples.
4. The observed results may be sensitive to the selected examples and random seeds.
5. No VERIFY calls were recorded, so the contribution of that action is not demonstrated.
6. The results do not establish statistical or practical superiority over the baselines.
7. This implementation is not an exact reproduction of the cited research systems.

## 7. Future work

Future experiments should increase the calibration, controller-training, and evaluation sample sizes; include more random seeds; investigate why VERIFY is not triggered; evaluate additional datasets and models; and compare against stronger, carefully matched baselines.

## 8. Reproduction and validation

The main and ablation runners are `experiments/run_experiments.py` and `experiments/run_ablations.py`. The PARAM RUDRA workflow is recorded in `run_eod_fast.sh`. Summary tables are generated using `experiments/export_tables.py`.

Run the software test suite with:

```bash
python -m unittest discover -s tests -v
```

The mock backend is intended for software smoke testing only; mock outputs are synthetic and are not part of the real Hugging Face benchmark.
