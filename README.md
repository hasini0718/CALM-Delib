# CALM-Delib — runnable research prototype

**Status:** Implementation prototype, NOT a completed empirical study, NOT exact MPDF/SoftRankPO replication, and NOT evidence of research superiority.

Based on the supplied CALM-Delib research guide and AAAI 2026 MPDF paper. Implements a frozen-LLM collaborative inference pipeline with three agents, PERSIST/REFINE/CONCEDE strategy rules, calibrated confidence, disagreement/budget features, CONTINUE/VERIFY/STOP, a lightweight rank-preference controller, data partitions, metrics, figures, and tests.

## Windows / Linux installation

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## No-model smoke test (synthetic software test, NOT research results)

```bash
python -m calm_delib.cli run --backend mock --mode fixed --output outputs/mock_fixed.jsonl
python -m calm_delib.cli run --backend mock --mode heuristic --output outputs/mock_adaptive.jsonl
python -m calm_delib.plots outputs/mock_fixed.jsonl outputs/mock_adaptive.jsonl
```


## Experimental Status

Only mock-backend software smoke tests have been validated. No real Qwen2.5-3B-Instruct inference or GSM8K/SVAMP benchmark evaluation has been completed. The model weights are cached, but the compute environment lacked the required PyTorch and Transformers runtime. Mock metrics are synthetic validation outputs, not real LLM performance results.

## CLI Modes and Analysis

Available --mode options for python -m calm_delib.cli run:
- single: Single-agent baseline (1 round, no deliberation)
- fixed: Fixed multi-round multi-agent deliberation
- heuristic: Confidence- and budget-aware heuristic controller (CONTINUE / VERIFY / STOP)
- learned: SoftRankPO-inspired rank-preference controller

Analyze generated JSONL outputs with: python -m calm_delib.cli analyze --input outputs/smoke.jsonl

## Synthetic Mock-Backend Validation Summary

All metrics below come from synthetic mock-backend execution (3 seeds, 20 items per seed) and validate end-to-end software execution only, not real LLM benchmark performance:

| Mode | Accuracy | Avg Tokens | Avg Rounds | ECE | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| single | 38.33% | 8.0 | 1.00 | 0.1452 | 0.2519 |
| fixed | 51.67% | 72.0 | 3.00 | 0.0577 | 0.2481 |
| heuristic | 51.67% | 72.0 | 3.00 | 0.0577 | 0.2481 |
| learned | 65.00% | 33.2 | 1.38 | 0.1471 | 0.2438 |

Note on mock ablations: Removing individual heuristic features (Disagreement, Budget State, Confidence, or VERIFY action) yielded identical mock metrics (51.67% accuracy, 72.0 tokens, 3.00 rounds, 0.00 verify rate), so individual component contributions remain empirically unvalidated until evaluated on a real LLM backend.

Diagnostic plots generated from the synthetic mock-backend summaries (main_aggregated_mock.csv and blations_mock.csv) are saved under igures/fig2_dataset_accuracy.png through igures/fig6_reliability_diagram.png alongside igures/fig1_architecture.png.

## PARAM RUDRA Benchmark Results (`Qwen/Qwen2.5-3B-Instruct` on `gsm8k`)

<!-- RESULTS_START -->
Pending completion of Slurm job `124626` (3 seeds: `42`, `43`, `44`; `100` calibration / `200` train / `200` eval items). Run `experiments/export_tables.py` after job completion to populate summary tables.
<!-- RESULTS_END -->
