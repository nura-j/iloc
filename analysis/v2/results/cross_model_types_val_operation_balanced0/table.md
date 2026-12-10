| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.54 | 0.67 | 0.43 | 0.58 | 0.5357 |
| Pool B | 0.77 | 0.81 | 0.64 | 0.63 | 0.7002 |
| A+B selection | 0.69 | 0.81 | 0.64 | 0.58 | 0.6708 |
| Pool A without motifs | 0.36 | 0.47 | 0.38 | 0.40 | 0.4069 |
| Best single condition | 0.70 | 0.63 | 0.33 | 0.46 | 0.5139 |
| Best single scalar condition | 0.16 | 0.49 | 0.35 | 0.46 | 0.3784 |
| Depth-two decision tree | 0.65 | 0.66 | 0.42 | 0.56 | 0.5586 |
| All positive | 0.42 | 0.42 | 0.44 | 0.44 | 0.4398 |
| Best conjunction (≤ 3 conditions) | 0.33 | 0.62 | 0.30 | 0.56 | 0.4572 |
| Depth-two tree on Pool B patterns | 0.58 | 0.71 | 0.74 | 0.39 | 0.6042 |
| Best conjunction of Pool B patterns | 0.37 | 0.82 | 0.48 | 0.49 | 0.5451 |
| WL-kernel SVM | 0.44 | 0.77 | 0.59 | 0.67 | 0.6274 |

10 models, 36 class folds; Pool B selected in 31 (35 strict training wins, 0 ties)
A+B vs Pool A: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Pool B: 0 wins, 3 losses, 7 ties, sign test p = 0.250
A+B vs Pool A without motifs: 10 wins, 0 losses, 0 ties, sign test p = 0.002
A+B vs Best single condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Best single scalar condition: 10 wins, 0 losses, 0 ties, sign test p = 0.002
A+B vs Depth-two decision tree: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs All positive: 10 wins, 0 losses, 0 ties, sign test p = 0.002
A+B vs Best conjunction (≤ 3 conditions): 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Depth-two tree on Pool B patterns: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best conjunction of Pool B patterns: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs WL-kernel SVM: 6 wins, 4 losses, 0 ties, sign test p = 0.754
-> analysis/v2/results/cross_model_types_val_operation_balanced0/summary.json
