| Learner | beneficiary | goal | greaterthan | instrument | ioi | location | path | source | sva | time | topic | Macro |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pool A | 0.33 | 0.22 | 0.81 | 0.23 | 0.70 | 0.24 | 0.30 | 0.23 | 0.31 | 0.18 | 0.17 | 0.3172 |
| Pool B | 0.38 | 0.26 | 0.94 | 0.47 | 0.87 | 0.27 | 0.43 | 0.31 | 0.61 | 0.54 | 0.25 | 0.4666 |
| A+B selection | 0.34 | 0.24 | 0.91 | 0.40 | 0.81 | 0.32 | 0.38 | 0.24 | 0.62 | 0.46 | 0.19 | 0.4281 |
| Pool A without motifs | 0.18 | 0.17 | 0.24 | 0.19 | 0.51 | 0.18 | 0.25 | 0.21 | 0.19 | 0.16 | 0.17 | 0.2192 |
| Best single condition | 0.32 | 0.30 | 0.77 | 0.25 | 0.86 | 0.27 | 0.25 | 0.24 | 0.39 | 0.28 | 0.22 | 0.3607 |
| Best single scalar condition | 0.29 | 0.30 | 0.78 | 0.25 | 0.86 | 0.26 | 0.25 | 0.25 | 0.34 | 0.28 | 0.22 | 0.3542 |
| Depth-two decision tree | 0.37 | 0.24 | 0.78 | 0.31 | 0.88 | 0.29 | 0.41 | 0.32 | 0.52 | 0.45 | 0.28 | 0.4242 |
| All positive | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 | 0.1732 |
| Best conjunction (≤ 3 conditions) | 0.47 | 0.34 | 0.76 | 0.22 | 0.85 | 0.33 | 0.27 | 0.33 | 0.34 | 0.29 | 0.19 | 0.3820 |
| Depth-two tree on Pool B patterns | 0.31 | 0.36 | 0.81 | 0.50 | 0.92 | 0.46 | 0.34 | 0.36 | 0.52 | 0.68 | 0.24 | 0.4864 |
| Best conjunction of Pool B patterns | 0.40 | 0.29 | 0.87 | 0.48 | 0.78 | 0.32 | 0.33 | 0.54 | 0.27 | 0.71 | 0.16 | 0.4550 |
| WL-kernel SVM | 0.37 | 0.17 | 0.81 | 0.25 | 0.93 | 0.28 | 0.27 | 0.22 | 0.52 | 0.42 | 0.26 | 0.3891 |
| Nearest circuit (shared edges) | 0.98 | 0.95 | 1.00 | 0.99 | 1.00 | 0.98 | 0.96 | 0.98 | 0.98 | 0.97 | 0.91 | 0.9707 |

10 models, 317 class folds; Pool B selected in 210 (270 strict training wins, 14 ties)
A+B vs Pool A: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Pool B: 4 wins, 6 losses, 0 ties, sign test p = 0.754
A+B vs Pool A without motifs: 10 wins, 0 losses, 0 ties, sign test p = 0.002
A+B vs Best single condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Best single scalar condition: 8 wins, 2 losses, 0 ties, sign test p = 0.109
A+B vs Depth-two decision tree: 4 wins, 6 losses, 0 ties, sign test p = 0.754
A+B vs All positive: 10 wins, 0 losses, 0 ties, sign test p = 0.002
A+B vs Best conjunction (≤ 3 conditions): 6 wins, 4 losses, 0 ties, sign test p = 0.754
A+B vs Depth-two tree on Pool B patterns: 2 wins, 8 losses, 0 ties, sign test p = 0.109
A+B vs Best conjunction of Pool B patterns: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs WL-kernel SVM: 5 wins, 5 losses, 0 ties, sign test p = 1.000
A+B vs Nearest circuit (shared edges): 0 wins, 10 losses, 0 ties, sign test p = 0.002
-> analysis/v2/results/learning/summary.json
