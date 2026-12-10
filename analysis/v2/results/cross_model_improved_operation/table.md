| Learner | greaterthan | ioi | semantic_role | sva | Macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.27 | 0.31 | 0.85 | 0.33 | 0.4588 |
| Pool B | 0.19 | 0.22 | 0.77 | 0.17 | 0.3518 |
| A+B selection | 0.19 | 0.29 | 0.77 | 0.33 | 0.4092 |
| Pool A without motifs | 0.15 | 0.25 | 0.85 | 0.16 | 0.3806 |
| Best single condition | 0.03 | 0.07 | 0.71 | 0.23 | 0.2820 |
| Best single scalar condition | 0.03 | 0.07 | 0.71 | 0.23 | 0.2820 |
| Depth-two decision tree | 0.11 | 0.39 | 0.34 | 0.29 | 0.2933 |
| All positive | 0.17 | 0.17 | 0.86 | 0.17 | 0.3677 |
| Best conjunction (≤ 3 conditions) | 0.00 | 0.18 | 0.72 | 0.30 | 0.3307 |
| Depth-two tree on Pool B patterns | 0.27 | 0.63 | 0.74 | 0.34 | 0.5075 |
| Best conjunction of Pool B patterns | 0.28 | 0.38 | 0.86 | 0.24 | 0.4542 |
| WL-kernel SVM | 0.26 | 0.73 | 0.87 | 0.44 | 0.5985 |

10 models, 36 class folds; Pool B selected in 23 (23 strict training wins, 0 ties)
A+B vs Pool A: 3 wins, 6 losses, 1 ties, sign test p = 0.508
A+B vs Pool B: 7 wins, 1 losses, 2 ties, sign test p = 0.070
A+B vs Pool A without motifs: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best single condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Best single scalar condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Depth-two decision tree: 9 wins, 1 losses, 0 ties, sign test p = 0.021
A+B vs All positive: 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Best conjunction (≤ 3 conditions): 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Depth-two tree on Pool B patterns: 4 wins, 6 losses, 0 ties, sign test p = 0.754
A+B vs Best conjunction of Pool B patterns: 4 wins, 6 losses, 0 ties, sign test p = 0.754
A+B vs WL-kernel SVM: 1 wins, 9 losses, 0 ties, sign test p = 0.021
-> analysis/v2/results/cross_model_improved_operation/summary.json
