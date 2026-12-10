| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.63 | 0.31 | 0.85 | 0.32 | 0.5205 |
| Pool B | 0.79 | 0.71 | 0.73 | 0.22 | 0.5819 |
| A+B selection | 0.79 | 0.71 | 0.73 | 0.22 | 0.5819 |
| Pool A without motifs | 0.15 | 0.25 | 0.85 | 0.16 | 0.3806 |
| Best single condition | 0.64 | 0.07 | 0.71 | 0.23 | 0.3927 |
| Best single scalar condition | 0.03 | 0.07 | 0.71 | 0.23 | 0.2820 |
| Depth-two decision tree | 0.60 | 0.39 | 0.58 | 0.29 | 0.4465 |
| All positive | 0.17 | 0.17 | 0.86 | 0.17 | 0.3677 |
| Best conjunction (≤ 3 conditions) | 0.55 | 0.18 | 0.72 | 0.30 | 0.4310 |
| Depth-two tree on Pool B patterns | 0.27 | 0.54 | 0.73 | 0.44 | 0.5203 |
| Best conjunction of Pool B patterns | 0.28 | 0.34 | 0.86 | 0.20 | 0.4323 |
| WL-kernel SVM | 0.26 | 0.73 | 0.87 | 0.44 | 0.5985 |

10 models, 36 class folds; Pool B selected in 36 (36 strict training wins, 0 ties)
A+B vs Pool A: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Pool B: 0 wins, 0 losses, 10 ties, sign test p = 1.000
A+B vs Pool A without motifs: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Best single condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Best single scalar condition: 10 wins, 0 losses, 0 ties, sign test p = 0.002
A+B vs Depth-two decision tree: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs All positive: 7 wins, 3 losses, 0 ties, sign test p = 0.344
A+B vs Best conjunction (≤ 3 conditions): 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Depth-two tree on Pool B patterns: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Best conjunction of Pool B patterns: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs WL-kernel SVM: 5 wins, 5 losses, 0 ties, sign test p = 1.000
-> analysis/v2/results/cross_model_types_neg_operation/summary.json
