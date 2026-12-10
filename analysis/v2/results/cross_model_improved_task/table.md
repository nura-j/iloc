| Learner | beneficiary | goal | greaterthan | instrument | ioi | location | path | source | sva | time | topic | Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.27 | 0.15 | 0.27 | 0.16 | 0.31 | 0.12 | 0.16 | 0.08 | 0.33 | 0.18 | 0.19 | 0.1965 |
| Pool B | 0.14 | 0.12 | 0.19 | 0.13 | 0.22 | 0.14 | 0.07 | 0.18 | 0.17 | 0.09 | 0.12 | 0.1395 |
| A+B selection | 0.19 | 0.12 | 0.19 | 0.13 | 0.29 | 0.14 | 0.07 | 0.13 | 0.33 | 0.09 | 0.15 | 0.1627 |
| Pool A without motifs | 0.18 | 0.17 | 0.15 | 0.16 | 0.25 | 0.14 | 0.16 | 0.19 | 0.16 | 0.17 | 0.17 | 0.1725 |
| Best single condition | 0.23 | 0.11 | 0.03 | 0.09 | 0.07 | 0.09 | 0.09 | 0.09 | 0.23 | 0.03 | 0.11 | 0.1093 |
| Best single scalar condition | 0.06 | 0.11 | 0.03 | 0.09 | 0.07 | 0.09 | 0.09 | 0.09 | 0.23 | 0.03 | 0.11 | 0.0928 |
| Depth-two decision tree | 0.11 | 0.15 | 0.11 | 0.01 | 0.39 | 0.03 | 0.10 | 0.14 | 0.29 | 0.09 | 0.11 | 0.1370 |
| All positive | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.1727 |
| Best conjunction (≤ 3 conditions) | 0.15 | 0.04 | 0.00 | 0.05 | 0.18 | 0.00 | 0.06 | 0.05 | 0.30 | 0.02 | 0.06 | 0.0862 |
| Depth-two tree on Pool B patterns | 0.23 | 0.17 | 0.28 | 0.08 | 0.63 | 0.21 | 0.21 | 0.19 | 0.36 | 0.60 | 0.06 | 0.2720 |
| Best conjunction of Pool B patterns | 0.20 | 0.09 | 0.14 | 0.12 | 0.43 | 0.23 | 0.12 | 0.12 | 0.16 | 0.53 | 0.17 | 0.2077 |
| WL-kernel SVM | 0.18 | 0.12 | 0.26 | 0.10 | 0.73 | 0.13 | 0.16 | 0.08 | 0.44 | 0.22 | 0.19 | 0.2297 |

10 models, 106 class folds; Pool B selected in 77 (77 strict training wins, 0 ties)
A+B vs Pool A: 4 wins, 6 losses, 0 ties, sign test p = 0.754
A+B vs Pool B: 7 wins, 2 losses, 1 ties, sign test p = 0.180
A+B vs Pool A without motifs: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best single condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Best single scalar condition: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Depth-two decision tree: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs All positive: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best conjunction (≤ 3 conditions): 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Depth-two tree on Pool B patterns: 2 wins, 8 losses, 0 ties, sign test p = 0.109
A+B vs Best conjunction of Pool B patterns: 1 wins, 9 losses, 0 ties, sign test p = 0.021
A+B vs WL-kernel SVM: 2 wins, 8 losses, 0 ties, sign test p = 0.109
-> analysis/v2/results/cross_model_improved_task/summary.json
