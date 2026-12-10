| Learner | beneficiary | goal | greaterthan | instrument | ioi | location | path | source | sva | time | topic | Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.27 | 0.15 | 0.63 | 0.16 | 0.31 | 0.12 | 0.16 | 0.08 | 0.28 | 0.15 | 0.19 | 0.2132 |
| Pool B | 0.05 | 0.35 | 0.79 | 0.05 | 0.66 | 0.08 | 0.02 | 0.19 | 0.23 | 0.16 | 0.10 | 0.2229 |
| A+B selection | 0.21 | 0.27 | 0.79 | 0.12 | 0.66 | 0.05 | 0.16 | 0.14 | 0.29 | 0.16 | 0.19 | 0.2560 |
| Pool A without motifs | 0.18 | 0.17 | 0.15 | 0.16 | 0.25 | 0.14 | 0.16 | 0.19 | 0.16 | 0.17 | 0.17 | 0.1725 |
| Best single condition | 0.23 | 0.11 | 0.64 | 0.09 | 0.07 | 0.09 | 0.09 | 0.09 | 0.23 | 0.03 | 0.11 | 0.1488 |
| Best single scalar condition | 0.06 | 0.11 | 0.03 | 0.09 | 0.07 | 0.09 | 0.09 | 0.09 | 0.23 | 0.03 | 0.11 | 0.0928 |
| Depth-two decision tree | 0.11 | 0.15 | 0.60 | 0.09 | 0.39 | 0.03 | 0.10 | 0.14 | 0.29 | 0.07 | 0.11 | 0.1737 |
| All positive | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.1727 |
| Best conjunction (≤ 3 conditions) | 0.15 | 0.04 | 0.55 | 0.05 | 0.18 | 0.00 | 0.06 | 0.05 | 0.30 | 0.02 | 0.06 | 0.1215 |
| Depth-two tree on Pool B patterns | 0.20 | 0.19 | 0.26 | 0.12 | 0.58 | 0.18 | 0.26 | 0.23 | 0.41 | 0.68 | 0.11 | 0.2898 |
| Best conjunction of Pool B patterns | 0.19 | 0.12 | 0.30 | 0.16 | 0.36 | 0.18 | 0.11 | 0.07 | 0.29 | 0.47 | 0.12 | 0.2099 |
| WL-kernel SVM | 0.18 | 0.12 | 0.26 | 0.10 | 0.73 | 0.13 | 0.16 | 0.08 | 0.44 | 0.22 | 0.19 | 0.2297 |

10 models, 106 class folds; Pool B selected in 53 (98 strict training wins, 0 ties)
A+B vs Pool A: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Pool B: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Pool A without motifs: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best single condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Best single scalar condition: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Depth-two decision tree: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs All positive: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best conjunction (≤ 3 conditions): 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Depth-two tree on Pool B patterns: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Best conjunction of Pool B patterns: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs WL-kernel SVM: 6 wins, 4 losses, 0 ties, sign test p = 0.754
-> analysis/v2/results/cross_model_types_val_task/summary.json
