# CALM-Delib — runnable research prototype

**Status:** Implementation prototype, NOT a completed empirical study, NOT exact MPDF/SoftRankPO replication, and NOT evidence of research superiority.

Based on the supplied CALM-Delib research guide and AAAI 2026 MPDF paper. Implements a frozen-LLM collaborative inference pipeline with three agents, PERSIST/REFINE/CONCEDE strategy rules, calibrated confidence, disagreement/budget features, CONTINUE/VERIFY/STOP, a lightweight rank-preference controller, data partitions, metrics, figures, and tests.

## System Architecture

CALM-Delib uses a confidence-aware multi-agent deliberation pipeline. Three agents collaborate, exchange feedback, estimate confidence, and use a decision controller to determine whether to continue, verify, or stop.

```mermaid
flowchart TD
    A["Input Reasoning Problem"] --> B["Three-Agent Collaborative Inference"]

    B --> C["Agent 1"]
    B --> D["Agent 2"]
    B --> E["Agent 3"]

    C --> F["Deliberation Strategy"]
    D --> F
    E --> F

    F --> G["PERSIST / REFINE / CONCEDE"]

    G --> H["Confidence Estimation"]
    H --> I["Disagreement and Budget Features"]

    I --> J["Decision Controller"]

    J --> K["CONTINUE"]
    J --> L["VERIFY"]
    J --> M["STOP"]

    K --> B
    L --> N["Additional Verification Feedback"]
    N --> B
    M --> O["Final Answer"]

    O --> P["Evaluation and Metrics"]
    P --> Q["Accuracy"]
    P --> R["Token Cost"]
    P --> S["Reliability"]
```

**Detailed architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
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

## Real GSM8K experiments (requires GPU and downloading Qwen model/dataset)

```bash
pip install -r requirements-llm.txt
# 1. Calibration on held-out portion of training split
python -m calm_delib.cli calibrate --backend hf --split calibration --limit 100 --output outputs/calibration_logs.jsonl
# 2. Baseline and adaptive comparison on dev (training-derived holdout)
python -m calm_delib.cli run --backend hf --split dev --mode fixed --limit 100 --output outputs/fixed_dev.jsonl
python -m calm_delib.cli run --backend hf --split dev --mode heuristic --limit 100 --output outputs/adaptive_dev.jsonl
# 3. Offline rollout collection and controller preference SFT
python -m calm_delib.cli collect --backend hf --split controller --limit 100 --output outputs/offline.jsonl
python -m calm_delib.cli train --input outputs/offline.jsonl
# 4. learned controller (independent dev data)
python -m calm_delib.cli run --backend hf --split dev --mode learned --limit 100 --output outputs/learned_dev.jsonl
python -m calm_delib.plots outputs/fixed_dev.jsonl outputs/adaptive_dev.jsonl outputs/learned_dev.jsonl
```

For a paper-quality evaluation, rerun fixed and learned on `--split test` with `--seed 42`, `43`, and `44` **after freezing settings on dev**. Keep the same backbone, decoding, benchmark revision, and sample IDs. Log raw outputs and report mean/std and paired uncertainty. Do not tune anything on test.

## Important fidelity limits

- `--backend mock` is only a pipeline check and **must never** be reported as LLM performance.
- Reasoner model is loaded in normal `transformers` precision; on restricted GPUs adapt loading explicitly (e.g. 4-bit with bitsandbytes) and record it. A 3B model may require substantial GPU memory.
- The P/R/C decisions are **heuristic** here, not a separately trained MPDF cross-attention network. Therefore this is an **MPDF-style baseline**.
- Learned controller uses an MLP classifier trained from **ranked offline action preferences**, an affordable **SoftRankPO-inspired proxy**. It does **not** implement the original SoftRankPO KL/entropy RL objective or true three-action counterfactual rollouts.
- Current verifier is an **additional independent LLM critique**; it is **not** a ground-truth deterministic checker. No correctness labels leak into inference. Token cost is tracked.
- Verification is only an additional feedback string for revisions; its accuracy/utility must be measured.
- GSM8K answer extraction is numeric only; symbolic MATH equivalence, HumanEval sandbox, MMLU choice parsing, and official evaluator parity are **not yet provided**. Do NOT present current parser as an official MATH metric.
- The confidence score is self-reported (fallback 0.5 when absent); confidence calibration is fitted only on the `calibration` subset of the official *training* split.
- Token measurement uses prompt+output token count per request in the HF backend. Mock uses approximate whitespace counts. Cached persistent-prefix token costs are not accounted for.
- The prototype's offline reward attribution is a **cached future-round proxy**; actual VERIFY and CONTINUE counterfactual branches were not executed for every state. Use genuine branching rollouts and explicit cost optimization before claiming SoftRankPO performance.
- Ensure benchmark exact revision/license and checkpoint commit are recorded for an archival run.

## Layout

- `calm_delib/core.py`: agents, voting, P/R/C and team controller loop
- `calm_delib/learning.py`: temperature scaling, ECE/Brier, rank preference MLP
- `calm_delib/data.py`: disjoint GSM8K train-derived splits and smoke exercises
- `calm_delib/cli.py`: calibrate, collect, train, run, analyze
- `calm_delib/plots.py`: reliability and accuracy/token figures
- `configs/`: declared reproduction and proposed profiles
- `tests/`: smoke/unit tests

## Suggested next research milestones

1. Replace heuristic P/R/C with a cross-attention learned action policy.
2. Collect actual branched counterfactual rollout rewards per controller action and implement the KL-regularized SoftRankPO equation.
3. Implement true deterministic math verification with no target leakage, and calibrated correctness estimates for the full answer selection.
4. Add official MATH symbolic scoring and optional HumanEval evaluation in a safely isolated environment.
5. Perform 3+ seed, matched-budget, ablation and robustness analyses and produce data-backed paper tables.
## System Architecture

The following diagram illustrates the overall CALM-Delib
pipeline, including multi-agent deliberation, confidence
estimation, decision control, and evaluation.

For the detailed architecture and component descriptions,
see [ARCHITECTURE.md](ARCHITECTURE.md).
## Experimental Methodology

### 1. Experimental Objective

The project investigates confidence-aware multi-agent deliberation and explores how confidence estimation, agent disagreement, and decision-control strategies can influence collaborative reasoning.

### 2. Experimental Pipeline

The implementation follows these stages:

1. **Input:** Load reasoning problems from the selected dataset or test inputs.
2. **Multi-agent inference:** Generate responses using three collaborating agents.
3. **Deliberation:** Apply PERSIST, REFINE, and CONCEDE strategy rules.
4. **Confidence estimation:** Estimate confidence and derive disagreement and budget-related features.
5. **Decision control:** Select CONTINUE, VERIFY, or STOP.
6. **Evaluation:** Record accuracy-related metrics, token usage, calibration, and reliability.

### 3. Software Validation

The current implementation has been tested using:

- Unit tests for calibration.
- Agent disagreement checks.
- Numerical utility tests.
- Pipeline execution tests.
- Rank-related tests.
- Mock backend execution.
- Experiment visualization generation.

The mock backend is intended to validate software execution and pipeline behavior. It is not evidence of real-world benchmark performance.

### 4. Results and Reproducibility

The repository currently includes generated mock experiment outputs and visualization files.

| Artifact | Location |
|---|---|
| Fixed-mode mock results | `outputs/mock_fixed.jsonl` |
| Adaptive-mode mock results | `outputs/mock_adaptive.jsonl` |
| Prediction outputs | `outputs/predictions.jsonl` |
| Accuracy vs. tokens | `outputs/figures/accuracy_vs_tokens.png` |
| Fixed-mode reliability | `outputs/figures/mock_fixed_reliability.png` |
| Adaptive-mode reliability | `outputs/figures/mock_adaptive_reliability.png` |

**Important:** These generated mock artifacts demonstrate pipeline execution, not validated benchmark improvements.

Real benchmark evaluation, multiple-seed experiments, ablations, and statistical comparisons remain future work.

### 5. Reproducibility

Install dependencies:

```bash
pip install -r requirements.txt
```

Run tests:

```bash
python -m unittest discover -s tests -v
```

Run fixed-mode mock experiment:

```bash
python -m calm_delib.cli run --backend mock --mode fixed --output outputs/mock_fixed.jsonl
```

Run adaptive-mode mock experiment:

```bash
python -m calm_delib.cli run --backend mock --mode heuristic --output outputs/mock_adaptive.jsonl
```

Generate visualizations:

```bash
python -m calm_delib.plots outputs/mock_fixed.jsonl outputs/mock_adaptive.jsonl
```

### 6. Research Limitations

- The current implementation is a research prototype.
- Mock execution does not establish reasoning accuracy.
- The controller is not an exact implementation of SoftRankPO.
- Real benchmark evaluation remains necessary.
- Research conclusions require controlled experiments and reproducible measurements.