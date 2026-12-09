# CALM-Delib: Project Report

## 1. Overview & Motivation
`CALM-Delib` explores calibrated deliberation and selective control for multi-step mathematical reasoning on `gsm8k`. Earlier exploratory checks—including a 2-example calibration pass (T ~ 20.0854) and a 10-example pilot (0.00 accuracy)—served only as initial pipeline smoke checks and have been superseded by a multi-seed evaluation on PARAM RUDRA.

## 2. Experimental Setup (PARAM RUDRA)
* **Cluster & Execution:** PARAM RUDRA (login01 / GPU compute nodes), executed via Slurm job 124626 (`run_param_rudra.sh`) with offline Hugging Face mode enabled and `--backend hf`.
* **Model & Dataset:** `Qwen/Qwen2.5-3B-Instruct` evaluated on `gsm8k` across three random seeds (`42`, `43`, and `44`), using `100` calibration examples, `200` training examples, and `200` evaluation examples.
* **Control & Deliberation Space:**
  * **Strategies:** `PERSIST`, `REFINE`, `CONCEDE`
  * **Actions:** `STOP`, `CONTINUE`, `VERIFY`
* **Configuration:** Managed via `configs/calm_delib.yaml` and CLI flags (`--backend hf`).

## 3. Results & Ablations
Final metrics are exported by `experiments/export_tables.py` from `calibrator_hf.json`, `main_aggregated_hf.json`, and `ablations_hf.json` into `outputs/summaries/tables_hf.md` and `outputs/summaries/tables_hf.tex` (and synced into `README.md` between `<!-- RESULTS_START -->` and `<!-- RESULTS_END -->`).

* **Calibration Summary (`calibrator_hf.json`):** [Pending Slurm job 124626 completion — run `experiments/export_tables.py` to populate]
* **Main Evaluation Across Seeds `42`, `43`, `44` (`main_aggregated_hf.json`):** [Pending Slurm job 124626 completion — `100` cal / `200` train / `200` eval on `gsm8k`]
* **Ablation Study (`ablations_hf.json`):** [Pending Slurm job 124626 completion — strategies `PERSIST`, `REFINE`, `CONCEDE` and actions `STOP`, `CONTINUE`, `VERIFY`]

## 4. Figures (`fig1`–`fig6`)
* **Figure 1 (`figures/fig1`):** [TBD — Calibration behavior and confidence/temperature curves on the 100-item calibration split]
* **Figure 2 (`figures/fig2`):** [TBD — Main accuracy and deliberation metrics across seeds 42, 43, and 44 on the 200-item eval split]
* **Figure 3 (`figures/fig3`):** [TBD — Strategy distribution across `PERSIST`, `REFINE`, and `CONCEDE`]
* **Figure 4 (`figures/fig4`):** [TBD — Control action distribution across `STOP`, `CONTINUE`, and `VERIFY`]
* **Figure 5 (`figures/fig5`):** [TBD — Compute/step trade-offs vs. accuracy on `gsm8k`]
* **Figure 6 (`figures/fig6`):** [TBD — Ablation comparison and error analysis for `Qwen/Qwen2.5-3B-Instruct`]

## 5. Limitations, Failure Modes & Next Steps
* **Offline Hugging Face Constraints:** Runs require pre-cached model weights and dataset files on PARAM RUDRA when offline flags are active.
* **3B Model Capacity & Multi-Step Arithmetic:** Multi-step chain-of-thought math on `gsm8k` remains sensitive to formatting, intermediate arithmetic slips, and calibration thresholds.
* **Post-Run Workflow:** Once job 124626 finishes, run `experiments/export_tables.py`, run the `unittest` suite, verify `git status`, and commit/push the populated summary artifacts.

## PARAM RUDRA 3-Seed Benchmark (`Qwen/Qwen2.5-3B-Instruct` on `gsm8k`)

- **Cluster & Job:** PARAM RUDRA Slurm job `124626` (`run_param_rudra.sh`), `calm_delib` Conda environment, offline Hugging Face cache (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), config `configs/calm_delib.yaml`.
- **Evaluation Setup:** `Qwen/Qwen2.5-3B-Instruct` on `gsm8k` across seeds `42`, `43`, and `44` (`100` calibration, `200` train, `200` eval items), followed by controller ablations (`200` eval items) and figure generation (`calm_delib/plots.py --backend hf --output figures`).
- **Summary & Report Artifacts:** `outputs/summaries/tables_hf.md` (injected into `README.md` between `<!-- RESULTS_START -->` and `<!-- RESULTS_END -->` via `experiments/export_tables.py`), paired with publication figures `fig1_architecture.png` through `fig6_reliability_diagram.png`.
- **Pending Values (Populate After Job `124626` Completes):**
  - Temperature scaling parameter ($T$): `PENDING`
  - Main multi-seed benchmark metrics (accuracy, average tokens, average rounds, verify calls, ECE, Brier): `PENDING`
  - Controller ablation metrics: `PENDING`
