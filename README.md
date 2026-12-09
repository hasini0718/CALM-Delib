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
