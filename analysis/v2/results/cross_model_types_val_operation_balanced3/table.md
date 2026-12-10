| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.53 | 0.66 | 0.48 | 0.51 | 0.5290 |
| Pool B | 0.74 | 0.76 | 0.53 | 0.58 | 0.6316 |
| A+B selection | 0.67 | 0.74 | 0.53 | 0.51 | 0.5991 |
| Pool A without motifs | 0.36 | 0.47 | 0.38 | 0.40 | 0.4069 |
| Best single condition | 0.53 | 0.69 | 0.41 | 0.54 | 0.5396 |
| Best single scalar condition | 0.16 | 0.63 | 0.37 | 0.41 | 0.4018 |
| Depth-two decision tree | 0.62 | 0.65 | 0.24 | 0.59 | 0.5145 |
| All positive | 0.42 | 0.42 | 0.44 | 0.44 | 0.4398 |
| Best conjunction (≤ 3 conditions) | 0.31 | 0.58 | 0.48 | 0.58 | 0.5019 |
| Depth-two tree on Pool B patterns | 0.58 | 0.59 | 0.53 | 0.42 | 0.5260 |
| Best conjunction of Pool B patterns | 0.41 | 0.74 | 0.53 | 0.49 | 0.5501 |
| WL-kernel SVM | 0.44 | 0.77 | 0.53 | 0.63 | 0.6005 |

10 models, 36 class folds; Pool B selected in 28 (35 strict training wins, 0 ties)
A+B vs Pool A: 5 wins, 4 losses, 1 ties, sign test p = 1.000
A+B vs Pool B: 0 wins, 4 losses, 6 ties, sign test p = 0.125
A+B vs Pool A without motifs: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best single condition: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Best single scalar condition: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Depth-two decision tree: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs All positive: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best conjunction (≤ 3 conditions): 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Depth-two tree on Pool B patterns: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Best conjunction of Pool B patterns: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs WL-kernel SVM: 5 wins, 5 losses, 0 ties, sign test p = 1.000
-> analysis/v2/results/cross_model_types_val_operation_balanced3/summary.json
