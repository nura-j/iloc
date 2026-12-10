| Learner | beneficiary | goal | greaterthan | instrument | ioi | location | path | source | sva | time | topic | Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.15 | 0.14 | 0.17 | 0.13 | 0.50 | 0.12 | 0.13 | 0.07 | 0.19 | 0.19 | 0.15 | 0.1731 |
| Pool B | 0.14 | 0.10 | 0.78 | 0.10 | 0.22 | 0.12 | 0.05 | 0.22 | 0.37 | 0.07 | 0.05 | 0.1854 |
| A+B selection | 0.13 | 0.11 | 0.68 | 0.12 | 0.24 | 0.14 | 0.13 | 0.13 | 0.34 | 0.07 | 0.09 | 0.1840 |
| Pool A without motifs | 0.16 | 0.16 | 0.15 | 0.13 | 0.15 | 0.16 | 0.16 | 0.16 | 0.16 | 0.19 | 0.16 | 0.1542 |
| Best single condition | 0.11 | 0.12 | 0.11 | 0.12 | 0.53 | 0.04 | 0.12 | 0.09 | 0.31 | 0.05 | 0.18 | 0.1603 |
| Best single scalar condition | 0.19 | 0.12 | 0.03 | 0.15 | 0.53 | 0.04 | 0.12 | 0.09 | 0.31 | 0.05 | 0.18 | 0.1652 |
| Depth-two decision tree | 0.17 | 0.09 | 0.25 | 0.14 | 0.61 | 0.02 | 0.02 | 0.11 | 0.26 | 0.24 | 0.12 | 0.1755 |
| All positive | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.1727 |
| Best conjunction (≤ 3 conditions) | 0.00 | 0.06 | 0.25 | 0.05 | 0.51 | 0.02 | 0.05 | 0.06 | 0.19 | 0.03 | 0.12 | 0.1139 |
| Depth-two tree on Pool B patterns | 0.15 | 0.11 | 0.21 | 0.13 | 0.54 | 0.25 | 0.15 | 0.07 | 0.32 | 0.54 | 0.07 | 0.2292 |
| Best conjunction of Pool B patterns | 0.24 | 0.06 | 0.41 | 0.14 | 0.74 | 0.16 | 0.19 | 0.16 | 0.49 | 0.56 | 0.13 | 0.2875 |
| WL-kernel SVM | 0.22 | 0.08 | 0.10 | 0.11 | 0.76 | 0.13 | 0.10 | 0.27 | 0.48 | 0.32 | 0.15 | 0.2434 |

10 models, 106 class folds; Pool B selected in 59 (106 strict training wins, 0 ties)
A+B vs Pool A: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Pool B: 6 wins, 3 losses, 1 ties, sign test p = 0.508
A+B vs Pool A without motifs: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best single condition: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best single scalar condition: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Depth-two decision tree: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs All positive: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Best conjunction (≤ 3 conditions): 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Depth-two tree on Pool B patterns: 3 wins, 7 losses, 0 ties, sign test p = 0.344
A+B vs Best conjunction of Pool B patterns: 1 wins, 9 losses, 0 ties, sign test p = 0.021
A+B vs WL-kernel SVM: 3 wins, 7 losses, 0 ties, sign test p = 0.344
-> analysis/v2_tau05/results/cross_model_types_val_task/summary.json
