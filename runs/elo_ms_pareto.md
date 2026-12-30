# Compute-Budget Elo/ms Pareto Study

- Hardware: Linux x86_64, Intel(R) Xeon(R) Platinum 8481C, 2 logical threads, GCC 12.2.0 (Release)
- Source revision: `aaffda40d5d8`
- Protocol: 12x12 board, 12 paired episodes per arm (seed0=9000), budgets_ms=[0.1, 0.25, 0.5, 1, 2, 5]
- Totals: 120 episodes, 540 paired matches, 56815 decisions, 84.78 s wall time
- Uncertainty: Bradley-Terry MLE with 400 percentile bootstrap resamples (95.0%, stats_seed=20261229)

## Agent Results

| Arm | Kind | BT Elo (95% CI) | Mean Score | Mean ms | p95 ms | Sims/dec | Deadline % | Elo/ms | Pareto |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| random | random | 493.4 [387.0, 579.8] | 0.50 | 0.0001 | 0.0001 | 0.0 | 0.0 | 0.0 | yes |
| greedy | greedy | 1169.0 [1106.5, 1231.2] | 22.25 | 0.0001 | 0.0002 | 0.0 | 0.0 | 4660558.5 | yes |
| rookie_qtable | rookie | 1150.5 [1076.9, 1210.6] | 21.83 | 0.0001 | 0.0002 | 0.0 | 0.0 | 4771274.4 | yes |
| pro_dqn | pro | 707.4 [659.7, 753.5] | 5.08 | 0.0721 | 0.0426 | 0.0 | 0.0 | 2967.8 | no |
| mcts_0.10ms | mcts_budget | 1343.7 [1285.4, 1408.1] | 29.75 | 0.5444 | 2.3782 | 2.3 | 100.0 | 1561.9 | yes |
| mcts_0.25ms | mcts_budget | 1385.9 [1326.6, 1454.5] | 31.67 | 0.7071 | 2.5055 | 3.0 | 100.0 | 1262.2 | yes |
| mcts_0.50ms | mcts_budget | 1339.9 [1266.9, 1407.0] | 30.75 | 0.9772 | 2.6968 | 4.9 | 100.0 | 866.3 | no |
| mcts_1.00ms | mcts_budget | 1452.7 [1380.5, 1527.6] | 35.33 | 1.6824 | 3.4665 | 7.8 | 100.0 | 570.2 | yes |
| mcts_2.00ms | mcts_budget | 1520.8 [1453.2, 1600.6] | 38.58 | 3.2143 | 5.7895 | 13.7 | 99.9 | 319.6 | yes |
| mcts_5.00ms | mcts_budget | 1436.7 [1375.9, 1504.0] | 35.17 | 5.6883 | 7.1198 | 26.4 | 99.6 | 165.8 | no |

## Pareto Frontier (Max BT Elo, Min Mean Decision ms)

| Arm | BT Elo (95% CI) | Mean ms | p95 ms | Elo/ms |
| --- | ---: | ---: | ---: | ---: |
| random | 493.4 [387.0, 579.8] | 0.0001 | 0.0001 | 0.0 |
| rookie_qtable | 1150.5 [1076.9, 1210.6] | 0.0001 | 0.0002 | 4771274.4 |
| greedy | 1169.0 [1106.5, 1231.2] | 0.0001 | 0.0002 | 4660558.5 |
| mcts_0.10ms | 1343.7 [1285.4, 1408.1] | 0.5444 | 2.3782 | 1561.9 |
| mcts_0.25ms | 1385.9 [1326.6, 1454.5] | 0.7071 | 2.5055 | 1262.2 |
| mcts_1.00ms | 1452.7 [1380.5, 1527.6] | 1.6824 | 3.4665 | 570.2 |
| mcts_2.00ms | 1520.8 [1453.2, 1600.6] | 3.2143 | 5.7895 | 319.6 |

## Latency-Budget Selections (p95 Budget First, Score Second)

| p95 Budget (ms) | Selected | Eligible Arms |
| ---: | --- | --- |
| 0.10 | greedy | greedy, pro_dqn, random, rookie_qtable |
| 0.25 | greedy | greedy, pro_dqn, random, rookie_qtable |
| 0.50 | greedy | greedy, pro_dqn, random, rookie_qtable |
| 1.00 | greedy | greedy, pro_dqn, random, rookie_qtable |
| 2.00 | greedy | greedy, pro_dqn, random, rookie_qtable |
| 5.00 | mcts_1.00ms | greedy, mcts_0.10ms, mcts_0.25ms, mcts_0.50ms, mcts_1.00ms, pro_dqn, random, rookie_qtable |
