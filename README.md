# CALM-Delib: Calibrated Deliberation and Selective Control

**Status:** Runnable research prototype with completed preliminary Hugging Face experiments on PARAM RUDRA. Results are exploratory and do not establish research superiority or constitute an exact replication of MPDF or SoftRankPO.

CALM-Delib explores confidence-calibrated multi-agent reasoning and controller-based decisions about whether to continue, verify, or stop. The implementation includes three agents, PERSIST/REFINE/CONCEDE strategies, calibrated confidence, disagreement and budget features, heuristic and learned controllers, evaluation metrics, ablations, plots, and tests.

## Experimental status

Real inference was completed using `Qwen/Qwen2.5-3B-Instruct` through the Hugging Face backend on PARAM RUDRA.

- Main evaluation: GSM8K and MATH; seeds 42, 43, and 44; 4 evaluation examples per seed (12 per dataset and mode).
- Calibration: 100 examples; temperature scaling parameter T = 2.4380.
- Controller training: 10 examples.
- Ablations: GSM8K; 3 seeds; 3 evaluation examples per seed (9 per variant).
- Execution used offline Hugging Face mode with cached model assets.

These are small-sample preliminary experiments. Accuracy and other metrics should be interpreted cautiously. The ablation evaluation uses a different, smaller evaluation sample from the main benchmark; its values should not be compared directly with main-benchmark values.

## Main observations

- On GSM8K, the learned controller matched the single-agent baseline's observed accuracy (66.67%) while using fewer average tokens than the fixed and heuristic multi-agent modes.
- On MATH, all four modes recorded 8.33% accuracy in this small evaluation. The learned mode used fewer tokens than fixed and heuristic modes.
- No VERIFY calls were recorded in the reported runs. Therefore, these experiments do not demonstrate a benefit from the VERIFY action.
- Several heuristic ablations produced identical observed metrics. This may indicate that the removed features or actions were not activated on these examples; it is not evidence that those components are generally unnecessary.

## Benchmark results

The generated benchmark tables are maintained between the markers below by `experiments/export_tables.py`.

<!-- RESULTS_START -->
# PARAM RUDRA GPU Benchmark Results (Qwen2.5-3B-Instruct)

- **Temperature Scaling Parameter ($T$):** `2.4380`

## 1. Main Multi-Seed Benchmark
3 seeds (42, 43, 44); 4 evaluation items per seed; 12 items per dataset and mode.

| Dataset | Mode | Accuracy | Avg Tokens | Avg Rounds | Verify Calls | ECE | Brier |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| gsm8k | single | 66.67% ± 11.79% | 221.8 ± 15.3 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.3009 ± 0.0703 | 0.1189 ± 0.0348 |
| gsm8k | fixed | 33.33% ± 11.79% | 1755.5 ± 213.5 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.3743 ± 0.0206 | 0.1963 ± 0.0113 |
| gsm8k | heuristic | 33.33% ± 11.79% | 1736.4 ± 211.0 | 2.58 ± 0.31 | 0.00 ± 0.00 | 0.3808 ± 0.0264 | 0.1975 ± 0.0105 |
| gsm8k | learned | 66.67% ± 11.79% | 666.8 ± 17.7 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.3000 ± 0.0399 | 0.1141 ± 0.0256 |
| math | single | 8.33% ± 11.79% | 238.3 ± 2.4 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.4824 ± 0.0249 | 0.2361 ± 0.0196 |
| math | fixed | 8.33% ± 11.79% | 2153.3 ± 6.2 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.4951 ± 0.0492 | 0.2549 ± 0.0464 |
| math | heuristic | 8.33% ± 11.79% | 2153.3 ± 6.2 | 3.00 ± 0.00 | 0.00 ± 0.00 | 0.4951 ± 0.0492 | 0.2549 ± 0.0464 |
| math | learned | 8.33% ± 11.79% | 718.3 ± 2.4 | 1.00 ± 0.00 | 0.00 ± 0.00 | 0.4177 ± 0.1164 | 0.2490 ± 0.0014 |

## 2. Controller Feature and Action Ablations
3 seeds; 3 evaluation items per seed; 9 items per ablation variant (GSM8K).
Accuracy and token values are mean ± standard deviation; other columns show means only.

| Ablation | Accuracy | Avg Tokens | Avg Rounds | Verify Calls | ECE | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Full CALM-Delib (Heuristic) | 33.33% ± 27.22% | 1666.8 ± 364.7 | 2.44 | 0.00 | 0.3605 | 0.1693 |
| Full CALM-Delib (Learned) | 77.78% ± 15.71% | 660.1 ± 38.5 | 1.00 | 0.00 | 0.2697 | 0.0932 |
| w/o Calibration (Raw Conf) | 44.44% ± 31.43% | 1456.1 ± 484.2 | 2.11 | 0.00 | 0.3002 | 0.1406 |
| w/o Disagreement Feature | 33.33% ± 27.22% | 1666.8 ± 364.7 | 2.44 | 0.00 | 0.3605 | 0.1693 |
| w/o Budget State Feature | 33.33% ± 27.22% | 1666.8 ± 364.7 | 2.44 | 0.00 | 0.3605 | 0.1693 |
| w/o VERIFY Action | 33.33% ± 27.22% | 1666.8 ± 364.7 | 2.44 | 0.00 | 0.3605 | 0.1693 |
| w/o Confidence Feature | 33.33% ± 27.22% | 1692.2 ± 362.2 | 3.00 | 0.00 | 0.3519 | 0.1677 |
<!-- RESULTS_END -->

## Figures

The generated figures are stored in `figures/`.

1. `fig1_architecture.png` — system architecture.
2. `fig2_dataset_accuracy.png` — accuracy by dataset and mode.
3. `fig3_tokens_and_rounds.png` — token and deliberation-round comparisons.
4. `fig4_accuracy_vs_tokens.png` — accuracy versus token cost.
5. `fig5_ablation_study.png` — controller ablation results.
6. `fig6_reliability_diagram.png` — confidence reliability analysis.

`fig2_comparison_pilot.png` is an earlier pilot figure and is not the final main-benchmark accuracy figure.

## Installation and tests

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Synthetic mock-backend smoke test

The mock backend is for software testing only. Its outputs are synthetic and must not be interpreted as model benchmark results.

```bash
python -m calm_delib.cli run --backend mock --mode fixed --output outputs/mock_fixed.jsonl
python -m calm_delib.cli run --backend mock --mode heuristic --output outputs/mock_adaptive.jsonl
python -m calm_delib.plots outputs/mock_fixed.jsonl outputs/mock_adaptive.jsonl
```

## CLI modes

- `single`: single-agent baseline.
- `fixed`: fixed multi-round deliberation.
- `heuristic`: confidence- and budget-aware heuristic controller.
- `learned`: learned rank-preference controller.

Analyze a generated JSONL file with:

```bash
python -m calm_delib.cli analyze --input outputs/smoke.jsonl
```

## Reproducibility artifacts

- `configs/calm_delib.yaml` — baseline GSM8K + MATH configuration.
- `configs/extended_benchmarks.yaml` — 5-dataset (`gsm8k`, `math`, `svamp`, `aime`, `amc`) and 12-variant ablation configuration.
- `experiments/run_experiments.py` — main multi-seed benchmark runner (supports `--tag`).
- `experiments/run_ablations.py` — heuristic and learned controller ablation runner (supports `--tag`).
- `experiments/export_tables.py` — summary table exporter (supports `--tag`).
- `experiments/finalize_extended_report.py` — injects `hf_extended` tables into `PROJECT_REPORT.md` and rebuilds `CALM-Delib_Submission.zip`.
- `run_eod_fast.sh` — PARAM RUDRA baseline experiment workflow (`Job 124776`).
- `run_extended_benchmarks.sh` — PARAM RUDRA extended 5-dataset and 12-variant ablation workflow (`Job 125071`).
- `outputs/summaries/` — aggregated CSV/JSON/Markdown summaries and calibration outputs (`*_hf.*` and `*_hf_extended.*`).
- `figures/` and `figures_extended/` — publication figures for the baseline and extended runs.
- `PROJECT_REPORT.md` — full technical report with methodology, verified PARAM RUDRA environment specs, baseline results, and extended evaluation results.

The controller checkpoint (`controller_hf.pkl`) is a generated binary artifact and is intentionally not required for the source-code repository. Model weights and raw run outputs are not included.

## Limitations

The main evaluation contains only 12 examples per dataset and mode, and the ablations contain 9 examples per variant. These sample sizes are far too small for broad generalization claims. The controller training set is also small. The observed results are preliminary, and further work should use larger evaluation sets, additional seeds, stronger baselines, repeated controller training, and more comprehensive analysis of when VERIFY is triggered.
