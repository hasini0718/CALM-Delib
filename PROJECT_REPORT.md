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

## 9. Research Gaps and Motivation

The base paper, MPDF, investigates collaborative deliberation among
multiple language-model agents using a learned meta-policy. CALM-Delib
builds on this direction by investigating confidence-calibrated,
budget-aware control of multi-agent deliberation.

The following research questions motivate this project:

1. **Confidence calibration:** How can confidence estimates be calibrated
   before they are used to decide whether further deliberation is needed?
2. **Adaptive computation:** Can a controller reduce unnecessary
   multi-agent reasoning while maintaining answer quality?
3. **Disagreement-aware decisions:** How should disagreement between
   agents influence the decision to continue, stop, or request verification?
4. **Budget awareness:** How can deliberation decisions account for
   computational cost as well as answer quality?
5. **Evaluation across tasks:** Do the observed effects generalize across
   mathematical reasoning and other benchmark categories?

These are the questions investigated by our extension. They should not
be interpreted as claims that the base paper does not address multi-agent
collaboration or learned deliberation policies.

## 10. Problem Statement

Multi-agent deliberation can improve reasoning by allowing multiple
language-model agents to propose and refine solutions. However, additional
reasoning rounds consume tokens and computational resources. Continuing
deliberation when the current answer is already reliable may waste budget,
while stopping too early may preserve an incorrect answer.

CALM-Delib investigates the design of a controller that uses calibrated
confidence, disagreement signals, and budget-related state information
to select deliberation actions.

The controller considers three actions:

- PERSIST: continue deliberation.
- REFINE: revise or improve the current solution.
- CONCEDE: stop deliberation and accept the current outcome.

A separate control decision determines whether to continue, verify, or
stop. The objective is to study the trade-off between answer accuracy,
calibration quality, token consumption, and deliberation cost.

## 11. Three Major Contributions

The project investigates the following three contributions:

1. **Confidence-calibrated deliberation:** Incorporating temperature-scaled
   confidence estimates into the deliberation-control process, so that
   decisions are informed by calibrated rather than only raw confidence.

2. **Budget- and disagreement-aware control:** Using confidence,
   inter-agent disagreement, and budget-related state features to study
   when additional reasoning is worthwhile.

3. **Comparative evaluation and component analysis:** Evaluating single-agent,
   fixed-round, heuristic, and learned deliberation strategies, together
   with component-wise ablations measuring their effects on accuracy,
   calibration, token usage, and reasoning rounds.

These contributions describe the implemented project direction.
Their effectiveness must be established by the reported experiments;
they are not claims of proven superiority over the base paper.

## 12. Proposed Methodology

CALM-Delib uses a multi-agent deliberation pipeline with three agents and
a maximum of three reasoning rounds. Each agent generates a candidate
solution, after which the controller evaluates the current deliberation
state.

The system uses the following information:

- Candidate answers and their confidence estimates.
- Agreement or disagreement between agent candidates.
- The number of deliberation rounds already used.
- The remaining token budget.
- Calibrated confidence obtained from a temperature-scaling procedure.

The deliberation controller selects among PERSIST, REFINE, and CONCEDE.
The separate control mechanism determines whether deliberation continues,
verification is requested, or the process stops.

The experimental comparison includes four modes:

1. Single-agent generation.
2. Fixed-round multi-agent deliberation.
3. Heuristic adaptive deliberation.
4. Learned adaptive deliberation.

The evaluation records answer accuracy, average generated tokens,
average deliberation rounds, verification calls, latency, expected
calibration error (ECE), and Brier score.

## 13. Extended Benchmark Evaluation Plan

The extended evaluation pipeline supports five datasets:

- GSM8K: grade-school mathematical reasoning.
- MATH: competition-level mathematical problem solving.
- SVAMP: arithmetic word problems.
- AIME 2024: advanced mathematical competition problems.
- AMC: American Mathematics Competitions problems.

Calibration and controller training use the GSM8K training partition.
The additional competition datasets are reserved for evaluation.

The initial extended run is configured for three random seeds
(42, 43, and 44), four controller modes, and up to ten evaluation
examples per dataset per seed. This is an initial cross-dataset
evaluation, not a substitute for a full-scale benchmark reproduction.

Results from datasets that cannot be loaded or evaluated must be
reported as unavailable, not as zero accuracy. Dataset versions,
evaluation sample counts, and any exclusions must be recorded.

The architecture diagram is provided in the figures directory.
Hardware details and software versions must be populated from the
actual Slurm execution environment; they must not be estimated.

## 14. Experimental Status and Provenance

To prevent conflating preliminary or queued runs with completed benchmarks,
all artifacts are separated by execution tag:

- **Completed baseline run (`hf` tag, Slurm Job `124776`):**
  - Covers GSM8K and MATH (4 evaluation items per seed across seeds 42, 43, 44)
    and 7-variant GSM8K ablations (3 items per seed).
  - Stored in `outputs/summaries/main_aggregated_hf.*`,
    `outputs/summaries/ablations_hf.*`, `outputs/summaries/tables_hf.md`,
    and `figures/`.
- **Queued extended multi-dataset run (`hf_extended` tag, Slurm Job `125071`):**
  - Covers GSM8K, MATH, SVAMP, AIME 2024, and AMC (10 evaluation items per
    seed across seeds 42, 43, 44) plus 12-variant heuristic and learned
    ablations on MATH (10 items per seed).
  - Configured to write exclusively to `outputs/summaries/*_hf_extended.*`,
    `outputs/summaries/tables_hf_extended.md`, and `figures_extended/`.
  - Results for SVAMP, AIME 2024, AMC, and the extended ablations remain
    **pending** until Slurm Job `125071` completes and must not be reported
    as zero or estimated beforehand.

### Verified Execution Environment (PARAM RUDRA)

- **Compute Node & GPU:** `ragpu008` — NVIDIA A100 80GB PCIe (81,920 MiB VRAM)
- **Python / OS:** Python `3.10.22` on `Linux 4.18.0-513.5.1.el8_9.x86_64`
- **Core Libraries:** `torch==2.5.1+cu121`, `transformers==4.57.6`, `datasets==5.0.1`, `scikit-learn==1.7.2`
