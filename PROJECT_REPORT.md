# CALM-Delib: Confidence-Aware Lightweight Multi-Agent Deliberation

## 1. Abstract

CALM-Delib is a runnable research prototype for collaborative inference using multiple language-model agents. It explores how confidence, disagreement, token budget, and lightweight decision policies can be used to control multi-agent deliberation.

The prototype uses three agents backed by Qwen2.5-3B-Instruct. It implements PERSIST, REFINE, and CONCEDE strategies, confidence calibration, disagreement-aware features, and STOP, CONTINUE, and VERIFY decisions.

A preliminary GSM8K experiment compares fixed, heuristic, and learned-controller modes. The learned controller reduced token usage and inference latency in the small evaluation, but all three approaches achieved zero accuracy on the evaluated examples. These results are preliminary and do not establish improved reasoning performance.

## 2. Introduction

Large language models can produce different answers when multiple agents independently reason about the same problem. Multi-agent deliberation attempts to use these differences to improve answer selection and reasoning.

However, additional reasoning rounds increase computational cost, token usage, and inference latency.

CALM-Delib explores a lightweight approach to controlling this process. Rather than always continuing deliberation, the system considers confidence, disagreement, and available budget when deciding whether to stop, continue, or request verification.

The project is an implementation prototype inspired by the supplied CALM-Delib research guide and AAAI 2026 MPDF paper.

## 3. Objectives

The main objectives are:

1. Implement a three-agent collaborative inference pipeline.
2. Implement PERSIST, REFINE, and CONCEDE response strategies.
3. Track confidence and disagreement between agents.
4. Explore STOP, CONTINUE, and VERIFY decisions.
5. Implement confidence calibration using temperature scaling.
6. Train a lightweight controller from ranked offline action preferences.
7. Compare fixed, heuristic, and learned deliberation modes.
8. Measure accuracy, token usage, latency, rounds, and calibration metrics.

## 4. System Architecture

The system consists of the following components:

### 4.1 Language-model backend

The prototype uses Qwen/Qwen2.5-3B-Instruct through the Hugging Face Transformers backend.

### 4.2 Three-agent collaboration

Three agents independently generate candidate responses. Their outputs are used to calculate disagreement and confidence-related features.

### 4.3 Agent strategies

- PERSIST: retain the current position when the agent considers it sufficiently supported.
- REFINE: revise or improve the current response.
- CONCEDE: accept a stronger alternative when appropriate.

These strategies are implemented as lightweight rules, not as a separately trained MPDF cross-attention network.

### 4.4 Decision controller

The controller considers features such as confidence, disagreement, changes in responses, and remaining budget.

It can select:
- STOP: terminate deliberation.
- CONTINUE: perform another reasoning round.
- VERIFY: request an additional critique.

### 4.5 Confidence calibration

Temperature scaling is used to adjust confidence estimates. Calibration quality is assessed using Expected Calibration Error (ECE) and Brier score.

### 4.6 Learned controller

A lightweight MLP classifier is trained using ranked offline action preferences.

This is a SoftRankPO-inspired proxy, not the original KL-regularized SoftRankPO optimization method.

## 5. Experimental Setup

| Parameter | Setting |
|---|---|
| Backbone | Qwen2.5-3B-Instruct |
| Benchmark | GSM8K |
| Evaluation split | Test |
| Evaluation examples | 10 |
| Agents | 3 |
| Maximum rounds | 2 |
| Maximum new tokens | 100 |
| Random seed | 42 |
| Modes | Fixed, Heuristic, Learned |
| Hardware | PARAM Rudra GPU node |
| Evaluation job | 122239 |

All three modes were evaluated on the same selected test examples with the same main configuration.

### 5.1 Controller training

A separate offline collection job generated 30 controller training examples.

The observed preferred-action distribution was:

| Preferred action | Examples |
|---|---:|
| STOP | 29 |
| CONTINUE | 1 |
| VERIFY | 0 |

The controller training process completed and saved a checkpoint. However, the strong class imbalance limits the reliability and generalization of the learned policy.

### 5.2 Calibration pilot

A small calibration pilot was run using two examples. The fitted temperature was approximately 20.0854.

This is a very small calibration sample and should not be treated as a reliable estimate of calibration quality.

## 6. Experimental Results

### 6.1 Comparison of deliberation modes

The following results were obtained from the 10-example GSM8K test pilot.

| Metric | Fixed | Heuristic | Learned |
|---|---:|---:|---:|
| Number of examples | 10 | 10 | 10 |
| Accuracy | 0.00 | 0.00 | 0.00 |
| Average tokens | 1432.8 | 1432.8 | 651.9 |
| Average rounds | 2.0 | 2.0 | 1.0 |
| Average verification calls | 0.0 | 0.0 | 0.0 |
| Average latency (seconds) | 23.1095 | 23.6160 | 9.5459 |
| ECE | 0.50 | 0.50 | 0.50 |
| Brier score | 0.25 | 0.25 | 0.25 |

### 6.2 Observations

1. All three modes achieved zero accuracy on the evaluated 10 examples.
2. The learned controller used fewer tokens than the fixed and heuristic modes.
3. The learned controller also had lower average inference latency.
4. The learned mode completed in an average of one round, compared with two rounds for the other modes.
5. ECE and Brier scores were identical across all three modes in this pilot.

The learned controller's lower token usage and latency are promising efficiency observations, but they came with no observed accuracy improvement.

### 6.3 Relative efficiency

Compared with the fixed baseline:

- Average token usage decreased by approximately 54.5%.
- Average latency decreased by approximately 58.7%.

These percentages describe this particular pilot only. They should not be generalized to larger datasets or different model configurations.

## 7. Implementation and Software Validation

The project includes the following main modules:

- calm_delib/core.py: agent interaction, voting, strategies, and deliberation control.
- calm_delib/learning.py: temperature calibration, calibration metrics, and learned controller.
- calm_delib/data.py: dataset loading and data partitions.
- calm_delib/cli.py: command-line interface for experiments, training, and analysis.
- calm_delib/plots.py: plotting utilities.
- tests/: unit and pipeline tests.

The project unit tests completed successfully:

- Calibration test
- Disagreement test
- Number normalization test
- Pipeline test
- Ranking test

The comparison job 122239 completed successfully with exit code 0:0.

All three comparison output files were generated, each containing 10 records.

## 8. Limitations

The current prototype has several important limitations:

1. The evaluation uses only 10 GSM8K test examples.
2. All three modes achieved zero accuracy in this pilot.
3. The controller training data contains 29 STOP preferences and only one CONTINUE preference.
4. No VERIFY preference was observed in the collected training examples.
5. Offline reward attribution uses a cached future-round proxy rather than true branched counterfactual rollouts.
6. The learned controller is an MLP preference classifier, not an exact SoftRankPO implementation.
7. PERSIST, REFINE, and CONCEDE are implemented using lightweight rules rather than a learned cross-attention architecture.
8. The verifier is an independent language-model critique, not a deterministic ground-truth checker.
9. Calibration was fitted using a very small pilot.
10. The experiments do not include multiple random seeds, statistical significance testing, or a comprehensive ablation study.

Consequently, the results should be interpreted as an initial software and experimental pilot rather than a completed empirical evaluation.

## 9. Future Work

Future improvements include:

1. Increase evaluation size and use multiple random seeds.
2. Collect more balanced controller training data.
3. Implement actual branched counterfactual rollouts for STOP, CONTINUE, and VERIFY.
4. Explore a learned cross-attention decision policy.
5. Implement the original KL-regularized SoftRankPO objective.
6. Improve confidence calibration with larger held-out datasets.
7. Introduce reliable deterministic verification where applicable.
8. Conduct ablation studies and matched-compute comparisons.
9. Evaluate on additional benchmarks with appropriate answer evaluators.

## 10. Conclusion

CALM-Delib demonstrates a runnable three-agent collaborative inference pipeline with confidence-aware features and multiple deliberation-control strategies.

The preliminary GSM8K comparison showed lower token usage and latency for the learned controller. However, all evaluated modes achieved zero accuracy on the 10-example pilot, and the controller was trained using highly imbalanced action preferences.

The project therefore establishes an initial implementation and experimental workflow, not evidence of superior reasoning performance.

Further work with larger datasets, balanced controller training, genuine counterfactual rollouts, and more rigorous evaluation is required.

## 11. Reproducibility and Artifacts

The repository contains:

- Source code and configuration files.
- Unit tests.
- Raw calibration and controller collection data.
- Trained controller checkpoint.
- Calibration summary.
- Fixed, heuristic, and learned comparison JSONL files.
- Experiment logs.
- Architecture figure.
- This project report.

The comparison outputs are stored in outputs/comparison/.

The trained controller is stored in outputs/controller_30_retry.pkl.

The calibration summary is stored in outputs/summaries/calibrator_pilot.json.
