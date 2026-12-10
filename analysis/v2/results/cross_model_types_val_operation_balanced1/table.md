| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.56 | 0.71 | 0.42 | 0.55 | 0.5402 |
| Pool B | 0.73 | 0.88 | 0.58 | 0.57 | 0.6722 |
| A+B selection | 0.40 | 0.88 | 0.58 | 0.55 | 0.6015 |
| Pool A without motifs | 0.36 | 0.47 | 0.38 | 0.39 | 0.4073 |
| Best single condition | 0.69 | 0.64 | 0.41 | 0.52 | 0.5523 |
| Best single scalar condition | 0.16 | 0.61 | 0.31 | 0.41 | 0.3831 |
| Depth-two decision tree | 0.75 | 0.65 | 0.33 | 0.51 | 0.5384 |
| All positive | 0.42 | 0.42 | 0.44 | 0.44 | 0.4398 |
| Best conjunction (≤ 3 conditions) | 0.52 | 0.59 | 0.43 | 0.58 | 0.5274 |
| Depth-two tree on Pool B patterns | 0.56 | 0.71 | 0.51 | 0.34 | 0.5208 |
| Best conjunction of Pool B patterns | 0.33 | 0.79 | 0.52 | 0.61 | 0.5744 |
| WL-kernel SVM | 0.42 | 0.77 | 0.57 | 0.67 | 0.6199 |

10 models, 36 class folds; Pool B selected in 29 (35 strict training wins, 0 ties)
A+B vs Pool A: 7 wins, 2 losses, 1 ties, sign test p = 0.180
A+B vs Pool B: 0 wins, 5 losses, 5 ties, sign test p = 0.062
A+B vs Pool A without motifs: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best single condition: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Best single scalar condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Depth-two decision tree: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs All positive: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best conjunction (≤ 3 conditions): 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Depth-two tree on Pool B patterns: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Best conjunction of Pool B patterns: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs WL-kernel SVM: 4 wins, 6 losses, 0 ties, sign test p = 0.754
-> analysis/v2/results/cross_model_types_val_operation_balanced1/summary.json
