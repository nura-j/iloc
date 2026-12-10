| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.17 | 0.50 | 0.85 | 0.19 | 0.4504 |
| Pool B | 0.78 | 0.22 | 0.81 | 0.37 | 0.5449 |
| A+B selection | 0.68 | 0.24 | 0.84 | 0.34 | 0.5326 |
| Pool A without motifs | 0.15 | 0.15 | 0.85 | 0.16 | 0.3465 |
| Best single condition | 0.11 | 0.53 | 0.84 | 0.31 | 0.4808 |
| Best single scalar condition | 0.03 | 0.53 | 0.84 | 0.31 | 0.4681 |
| Depth-two decision tree | 0.25 | 0.61 | 0.56 | 0.26 | 0.4144 |
| All positive | 0.17 | 0.17 | 0.86 | 0.17 | 0.3677 |
| Best conjunction (≤ 3 conditions) | 0.25 | 0.51 | 0.65 | 0.19 | 0.4092 |
| Depth-two tree on Pool B patterns | 0.16 | 0.59 | 0.59 | 0.47 | 0.4668 |
| Best conjunction of Pool B patterns | 0.35 | 0.70 | 0.74 | 0.43 | 0.5608 |
| WL-kernel SVM | 0.10 | 0.76 | 0.85 | 0.48 | 0.5788 |

10 models, 36 class folds; Pool B selected in 27 (36 strict training wins, 0 ties)
A+B vs Pool A: 7 wins, 2 losses, 1 ties, sign test p = 0.180
A+B vs Pool B: 1 wins, 3 losses, 6 ties, sign test p = 0.625
A+B vs Pool A without motifs: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best single condition: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best single scalar condition: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Depth-two decision tree: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs All positive: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs Best conjunction (≤ 3 conditions): 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Depth-two tree on Pool B patterns: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Best conjunction of Pool B patterns: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs WL-kernel SVM: 4 wins, 6 losses, 0 ties, sign test p = 0.754
-> analysis/v2_tau05/results/cross_model_types_val_operation/summary.json
