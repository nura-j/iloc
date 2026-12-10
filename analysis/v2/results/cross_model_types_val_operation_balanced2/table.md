| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.55 | 0.71 | 0.37 | 0.57 | 0.5322 |
| Pool B | 0.75 | 0.75 | 0.49 | 0.58 | 0.6259 |
| A+B selection | 0.64 | 0.73 | 0.49 | 0.55 | 0.5937 |
| Pool A without motifs | 0.36 | 0.47 | 0.37 | 0.40 | 0.4047 |
| Best single condition | 0.71 | 0.72 | 0.31 | 0.52 | 0.5494 |
| Best single scalar condition | 0.16 | 0.50 | 0.31 | 0.42 | 0.3623 |
| Depth-two decision tree | 0.67 | 0.62 | 0.38 | 0.53 | 0.5356 |
| All positive | 0.42 | 0.42 | 0.44 | 0.44 | 0.4398 |
| Best conjunction (≤ 3 conditions) | 0.40 | 0.62 | 0.24 | 0.57 | 0.4557 |
| Depth-two tree on Pool B patterns | 0.55 | 0.69 | 0.62 | 0.30 | 0.5294 |
| Best conjunction of Pool B patterns | 0.57 | 0.77 | 0.50 | 0.56 | 0.5974 |
| WL-kernel SVM | 0.38 | 0.77 | 0.52 | 0.61 | 0.5739 |

10 models, 36 class folds; Pool B selected in 29 (35 strict training wins, 0 ties)
A+B vs Pool A: 6 wins, 3 losses, 1 ties, sign test p = 0.508
A+B vs Pool B: 0 wins, 4 losses, 6 ties, sign test p = 0.125
A+B vs Pool A without motifs: 10 wins, 0 losses, 0 ties, sign test p = 0.002
A+B vs Best single condition: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Best single scalar condition: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Depth-two decision tree: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs All positive: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best conjunction (≤ 3 conditions): 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Depth-two tree on Pool B patterns: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Best conjunction of Pool B patterns: 5 wins, 4 losses, 1 ties, sign test p = 1.000
A+B vs WL-kernel SVM: 6 wins, 4 losses, 0 ties, sign test p = 0.754
-> analysis/v2/results/cross_model_types_val_operation_balanced2/summary.json
