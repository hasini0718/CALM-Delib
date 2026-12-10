# CALM-Delib: Calibrated Deliberation and Selective Control for Mathematical Reasoning

## Abstract

CALM-Delib is a runnable prototype for studying calibrated confidence and selective control in multi-agent mathematical reasoning. The system combines multiple reasoning agents, PERSIST/REFINE/CONCEDE strategies, confidence calibration, and controller decisions intended to select CONTINUE, VERIFY, or STOP. We evaluated four inference modes using Qwen2.5-3B-Instruct on GSM8K and MATH on the PARAM RUDRA GPU environment. The preliminary main evaluation used three seeds and four examples per seed. A separate GSM8K ablation used three seeds and three examples per variant. On GSM8K, the learned controller matched the observed single-agent accuracy while using fewer tokens than fixed and heuristic deliberation. On MATH, all modes had the same observed accuracy, while the learned mode used fewer tokens. Because the evaluation sets are very small, these results are exploratory and do not establish general superiority.

## 1. Motivation and approach

Multi-agent reasoning can increase computational cost because multiple agents may generate and refine candidate solutions. A controller that uses confidence and other state information may help decide when additional deliberation is worthwhile.

CALM-Delib implements a pipeline with three agents and three strategy labels: PERSIST, REFINE, and CONCEDE. It supports a single-agent baseline, fixed multi-round deliberation, a heuristic controller, and a learned rank-preference controller. The controller interface includes CONTINUE, VERIFY, and STOP actions. Confidence calibration is included to transform raw confidence estimates before they are used by the controller.

The implementation is a research prototype inspired by the supplied project guide and related multi-agent deliberation work. It is not an exact replication of MPDF or SoftRankPO.

## 2. Experimental configuration

Experiments used `Qwen/Qwen2.5-3B-Instruct` through the Hugging Face backend on PARAM RUDRA, with offline model access.

The calibration stage used 100 examples and produced a temperature scaling parameter of **T = 2.4380**. The controller training stage used 10 examples. Main evaluation covered GSM8K and MATH using seeds 42, 43, and 44, with four evaluation examples per seed. Thus, each dataset/mode combination contains 12 evaluated examples.

The separate GSM8K ablation experiment used three seeds and three evaluation examples per seed, for nine examples per variant. Since this is a different and smaller evaluation sample, ablation accuracy should not be directly compared with main-benchmark accuracy.

## 3. Main results

On GSM8K, the single-agent and learned modes both achieved **66.67% ± 11.79%** accuracy. Fixed and heuristic deliberation each achieved **33.33% ± 11.79%**. Average token use was 221.8 for single-agent, 1,755.5 for fixed, 1,736.4 for heuristic, and 666.8 for learned mode.

On MATH, all four modes achieved **8.33% ± 11.79%** accuracy. Average token use was 238.3 for single-agent, 2,153.3 for fixed, 2,153.3 for heuristic, and 718.3 for learned mode.

These observations suggest that, on the small evaluated samples, the learned mode used fewer tokens than fixed and heuristic deliberation without reducing the observed accuracy relative to the single-agent baseline. They do not demonstrate that the learned controller is generally more accurate or more efficient on broader data.

## 4. Ablation observations

The GSM8K ablation evaluated seven variants. The full learned variant recorded **77.78% ± 15.71%** accuracy and **660.1 ± 38.5** average tokens. The full heuristic variant recorded **33.33% ± 27.22%** accuracy and **1,666.8 ± 364.7** average tokens.

Several heuristic feature-removal variants produced identical observed metrics to the full heuristic variant. No VERIFY calls were recorded in the reported runs. Therefore, these experiments do not establish the contribution of VERIFY or prove that the removed features are unnecessary.

## 5. Limitations and next steps

The main evaluation contains only 12 examples per dataset/mode, the ablations contain nine examples per variant, and controller training uses 10 examples. Such small samples are highly limited for drawing general conclusions. The results should be treated as preliminary evidence that the implementation runs and produces measurable differences in token use, accuracy, and calibration metrics.

Next steps include larger evaluation sets, additional seeds, larger controller-training data, investigation of VERIFY activation, additional models and datasets, and stronger matched baselines.

## 6. Reproducibility

The project provides main and ablation runners, a PARAM RUDRA workflow script, CSV/JSON summaries, plots, and a unit-test suite. Run `python -m unittest discover -s tests -v` to execute the software tests. Synthetic mock-backend outputs are used only for software smoke testing and are not real model benchmark results.
