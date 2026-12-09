# CALM-Delib

A runnable research prototype exploring confidence-aware multi-agent deliberation.

## Overview

CALM-Delib explores collaborative reasoning using three agents, confidence estimation, disagreement features, and a lightweight decision controller.

The prototype includes:
- Three-agent collaborative inference
- PERSIST, REFINE, and CONCEDE strategies
- Confidence calibration
- CONTINUE, VERIFY, and STOP controller actions
- A lightweight rank-preference controller
- Experiment outputs and evaluation metrics

## Architecture

```mermaid
flowchart TD
    A[Input Problem] --> B[Three Agents]
    B --> C[Deliberation Strategies]
    C --> D[Confidence and Disagreement]
    D --> E[Decision Controller]
    E --> F[CONTINUE / VERIFY / STOP]
    F --> G[Final Answer]
    G --> H[Evaluation]
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for more details.

## Project Structure

```text
CALM-Delib/
├── calm_delib/
├── configs/
├── outputs/
├── tests/
├── ARCHITECTURE.md
├── README.md
└── requirements.txt
```

## Installation

Create and activate a virtual environment.

**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Project

Run the fixed-mode mock experiment:

```bash
python -m calm_delib.cli run --backend mock --mode fixed --output outputs/mock_fixed.jsonl
```

Run the adaptive-mode mock experiment:

```bash
python -m calm_delib.cli run --backend mock --mode heuristic --output outputs/mock_adaptive.jsonl
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Limitations

- This is a runnable research prototype, not a completed empirical study.
- Mock experiments validate software execution, not real LLM performance.
- The PERSIST/REFINE/CONCEDE controller uses heuristic rules.
- The learned controller is a SoftRankPO-inspired proxy, not an exact implementation of the original method.
- Real benchmark evaluation and further validation are still required.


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

