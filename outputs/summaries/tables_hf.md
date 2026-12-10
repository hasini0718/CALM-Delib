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
