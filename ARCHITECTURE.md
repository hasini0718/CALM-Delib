# CALM-Delib Architecture

## Overview

CALM-Delib is a runnable research prototype for confidence-aware multi-agent deliberation. It explores collaborative inference using three agents, confidence signals, disagreement features, and a lightweight decision controller.

## System Architecture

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

## Main Components

| Component | Responsibility |
|---|---|
| `core.py` | Agents, voting, deliberation strategies and controller loop |
| `learning.py` | Temperature scaling, ECE/Brier metrics and rank-preference MLP |
| `data.py` | GSM8K-derived data splits and smoke exercises |
| `cli.py` | Calibration, collection, training, execution and analysis |
| `plots.py` | Reliability and accuracy/token visualizations |
| `configs/` | Reproduction and proposed configurations |
| `tests/` | Unit and smoke tests |

## Deliberation Strategies

- **PERSIST:** Maintain the current position.
- **REFINE:** Revise the response using feedback.
- **CONCEDE:** Accept a different position.

## Controller Actions

- **CONTINUE:** Continue deliberation.
- **VERIFY:** Request additional verification feedback.
- **STOP:** End deliberation and produce an answer.

## Evaluation

The prototype tracks:

- Answer accuracy
- Token usage
- Confidence calibration
- Reliability
- Agent disagreement

## Current Implementation Status

This repository represents a runnable research prototype, not a completed empirical study or exact MPDF/SoftRankPO replication.

Mock experiments validate software execution and pipeline behavior. Real benchmark performance and research claims require further experiments.

See [README.md](README.md) for installation, execution instructions, limitations, and future research milestones.
## Backend & Reporting Pipeline

- **Hugging Face Backend (`--backend hf`):** Runs `Qwen/Qwen2.5-3B-Instruct` on `gsm8k` across seeds `42`, `43`, and `44` (`100` calibration, `200` train, `200` eval) with offline Hugging Face mode on PARAM RUDRA.
- **Strategies & Actions:** Uses deliberation strategies (`PERSIST`, `REFINE`, `CONCEDE`) paired with controller actions (`CONTINUE`, `VERIFY`, `STOP`).
- **Table Export (`experiments/export_tables.py`):** Reads `calibrator_hf.json`, `main_aggregated_hf.json`, and `ablations_hf.json` to generate `outputs/summaries/tables_hf.md` and `outputs/summaries/tables_hf.tex`, updating `README.md` between `<!-- RESULTS_START -->` and `<!-- RESULTS_END -->`.
