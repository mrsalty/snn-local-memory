## Screen (val, seed 0, kp_joint, 8 epochs)

| eta | D4 logreg val | lam | D4 shared val | head train acc L1-L4 |
|---|---|---|---|---|
| 0.01 | 69.48 | 0.03 | 57.06 | 0.601 / 0.598 / 0.561 / 0.314 |
| 0.03 | 72.06 | 0.01 | 62.04 | 0.618 / 0.631 / 0.633 / 0.537 |
| 0.1 | 71.26 | 0.01 | 61.90 | 0.606 / 0.612 / 0.625 / 0.537 |

## Test runs (IF)

| run | D2 logreg val | D2 logreg test | D4 logreg val | D4 logreg test | lam D2/D4 | D4 logreg train | shared test D1/D2/D3/D4 | head train acc L1-L4 | train min |
|---|---|---|---|---|---|---|---|---|---|
| t_dfa_joint_s0 | 65.14 | 63.97 | 65.52 | 64.35 | 0.01/0.03 | 80.53 | 50.12/51.43/53.30/54.37 | 0.551 / 0.561 / 0.584 / 0.595 | 39 |
| t_kp_greedy20_s0 | 72.20 | 72.13 | 76.24 | 76.00 | 0.03/0.03 | 91.93 | 58.83/63.04/66.97/69.26 | 0.628 / 0.685 / 0.743 / 0.804 | 57 |
| t_kp_joint_s0 | 71.80 | 71.79 | 74.30 | 74.23 | 0.01/0.03 | 87.00 | 58.83/61.82/64.78/65.29 | 0.628 / 0.664 / 0.686 / 0.652 | 23 |
| t_kp_joint_s1 | 71.60 | 70.61 | 74.16 | 73.71 | 0.01/0.03 | 87.02 | 58.71/61.84/64.49/64.75 | 0.628 / 0.663 / 0.685 / 0.652 | 23 |
| t_kp_joint_s2 | 71.62 | 71.08 | 73.80 | 73.52 | 0.03/0.03 | 86.90 | 58.50/61.77/64.44/64.64 | 0.628 / 0.662 / 0.681 / 0.648 | 23 |

## Supplementary re-probes (extended lambda grid)

| run | depth | logreg val | logreg test | lam |
|---|---|---|---|---|
| sup_r2_D2_s0 | 2 | 77.92 | 77.70 | 0.001 |
| sup_r2_D4_s0 | 4 | 83.58 | 82.72 | 0.001 |
| sup_step2a_kp_std_if_s0 | 2 | 68.88 | 68.75 | 0.03 |
| sup_step2a_kp_std_if_s0 | 4 | 72.30 | 71.87 | 0.03 |

## Gates (kp_joint n=3: D2 71.16, D4 73.82 ± 0.37)

- H1 D4 >= 73.74: PASS (+2.08 vs greedy-5)
- H2 R2 D4 gap 8.89 <= 6.0: FAIL
- H3 gap D4 8.89 <= gap D2 6.56: FAIL
- H4 kp_joint s0 D4 74.23 > dfa_joint s0 D4 64.35: PASS (+9.88)
- Attribution s0 D4: greedy-5 71.74 (n=3 mean), greedy-20 76.00, joint-20 74.23; D2: greedy-20 72.13, joint-20 71.79
