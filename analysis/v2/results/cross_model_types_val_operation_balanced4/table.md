| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.63 | 0.70 | 0.34 | 0.56 | 0.5310 |
| Pool B | 0.79 | 0.80 | 0.45 | 0.58 | 0.6348 |
| A+B selection | 0.70 | 0.80 | 0.45 | 0.55 | 0.6136 |
| Pool A without motifs | 0.36 | 0.47 | 0.39 | 0.39 | 0.4101 |
| Best single condition | 0.69 | 0.72 | 0.32 | 0.44 | 0.5235 |
| Best single scalar condition | 0.16 | 0.48 | 0.32 | 0.44 | 0.3663 |
| Depth-two decision tree | 0.65 | 0.63 | 0.21 | 0.59 | 0.5045 |
| All positive | 0.42 | 0.42 | 0.44 | 0.44 | 0.4398 |
| Best conjunction (≤ 3 conditions) | 0.38 | 0.58 | 0.23 | 0.61 | 0.4525 |
| Depth-two tree on Pool B patterns | 0.77 | 0.74 | 0.57 | 0.33 | 0.5838 |
| Best conjunction of Pool B patterns | 0.39 | 0.76 | 0.58 | 0.44 | 0.5604 |
| WL-kernel SVM | 0.44 | 0.75 | 0.58 | 0.64 | 0.6139 |

10 models, 36 class folds; Pool B selected in 31 (35 strict training wins, 0 ties)
A+B vs Pool A: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Pool B: 0 wins, 3 losses, 7 ties, sign test p = 0.250
A+B vs Pool A without motifs: 9 wins, 0 losses, 1 ties, sign test p = 0.004
A+B vs Best single condition: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Best single scalar condition: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Depth-two decision tree: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs All positive: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best conjunction (≤ 3 conditions): 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Depth-two tree on Pool B patterns: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Best conjunction of Pool B patterns: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs WL-kernel SVM: 4 wins, 6 losses, 0 ties, sign test p = 0.754
-> analysis/v2/results/cross_model_types_val_operation_balanced4/summary.json
