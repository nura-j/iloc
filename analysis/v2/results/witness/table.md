| Labels / clause | Groups (targets) | Size | Witness effect | Control | Control effect | Witness ahead–behind | Sign p | Wilcoxon p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain|chain | 27 (7) | 1.7 | 2.048 | random | 0.129 | 17–10 | 0.248 | 0.162 |
| chain|chain | 27 (7) | 1.7 | 2.048 | same_layer | 0.057 | 16–11 | 0.442 | 0.0642 |
| chain|chain | 27 (7) | 1.7 | 2.048 | same_type | 0.182 | 11–2 | 0.0225 | 0.0933 |
| chain|chain | 27 (7) | 1.7 | 2.048 | top_attribution | 3.831 | 5–22 | 0.00151 | 9.79e-05 |
| operation|B | 81 (10) | 20.9 | 1.821 | random | 1.319 | 44–28 | 0.0764 | 0.0508 |
| operation|B | 81 (10) | 20.9 | 1.821 | same_layer | 0.487 | 17–8 | 0.108 | 0.0173 |
| operation|B | 81 (10) | 20.9 | 1.821 | same_type | 0.199 | 3–0 | 0.25 | 0.25 |
| operation|B | 81 (10) | 20.9 | 1.821 | top_attribution | 3.106 | 6–75 | 2.91e-16 | 1.64e-13 |
| source|B | 324 (10) | 21.6 | 1.534 | random | 0.765 | 186–123 | 0.000403 | 2.61e-09 |
| source|B | 324 (10) | 21.6 | 1.534 | same_layer | 0.236 | 127–63 | 3.99e-06 | 1.32e-11 |
| source|B | 324 (10) | 21.6 | 1.534 | same_type | 0.076 | 21–7 | 0.0125 | 0.000875 |
| source|B | 324 (10) | 21.6 | 1.534 | top_attribution | 2.987 | 47–277 | 8.06e-41 | 7.45e-44 |
| task|B | 39 (10) | 45.4 | 1.978 | random | 1.121 | 21–13 | 0.229 | 0.0358 |
| task|B | 39 (10) | 45.4 | 1.978 | same_layer | 0.201 | 12–4 | 0.0768 | 0.00336 |
| task|B | 39 (10) | 45.4 | 1.978 | same_type | 0.159 | 4–1 | 0.375 | 0.125 |
| task|B | 39 (10) | 45.4 | 1.978 | top_attribution | 3.168 | 4–35 | 3.35e-07 | 7.89e-08 |

| Chain level | Groups | Size | Witness effect | Per component | Random control |
| --- | --- | --- | --- | --- | --- |
| H1 | 10 | 1.7 | 1.394 | 0.715 | 0.128 |
| H2 | 10 | 1.8 | 1.492 | 0.709 | 0.124 |
| H3 | 6 | 1.7 | 2.227 | 1.072 | 0.141 |
| H4 | 1 | 2.0 | 13.090 | 6.545 | 0.128 |

| Target | Witness sets | Own-task drop | Random | Specificity | Random | Own-task rank | Attribution percentile | Overlap with top |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Llama3.21B | 45 | 1.706 | 0.990 | 0.669 | -0.152 | 4.6 | 0.84 | 0.12 |
| Llama3.23B | 34 | 1.294 | 0.813 | 0.481 | -0.051 | 5.4 | 0.89 | 0.10 |
| Qwen2.50.5B | 43 | 1.978 | 1.164 | 0.644 | -0.212 | 4.8 | 0.81 | 0.11 |
| Qwen2.51.5B | 37 | 2.197 | 1.158 | 0.794 | 0.089 | 4.6 | 0.80 | 0.12 |
| Qwen2.53B | 84 | 1.848 | 1.081 | 0.262 | -0.098 | 5.2 | 0.73 | 0.22 |
| gpt2 | 28 | 1.129 | 0.897 | 0.103 | -0.035 | 5.4 | 0.80 | 0.11 |
| gpt2large | 40 | 1.693 | 1.119 | 0.442 | 0.045 | 5.0 | 0.86 | 0.15 |
| pythia14m | 16 | 1.856 | 0.525 | 0.376 | -0.352 | 5.9 | 0.58 | 0.18 |
| pythia1b | 18 | 1.545 | 1.158 | 0.844 | 0.032 | 3.8 | 0.79 | 0.09 |
| pythia410m | 43 | 1.795 | 1.122 | 0.681 | 0.031 | 4.6 | 0.81 | 0.12 |

- sets without a random control: 27
- sets named only by a chain body learned in the target: 2
- own vs random: targets_ahead 10, targets_behind 0, sign_p 0.00195, mean_witness 1.74, mean_random 1.04
- specificity vs random: targets_ahead 10, targets_behind 0, sign_p 0.00195, mean_witness 0.507, mean_random -0.0658
- own task rank: mean_rank 4.95, first 88, sets 388, mean_tasks 10.5
- attribution: mean_percentile 0.796, mean_top_overlap 0.143

| Labels | Control | Groups | Witness | Control | Groups ahead–behind | Sign p | Models ahead–behind | Sign p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chain | same_function | 25 | 2.190 | 0.299 | 18–7 | 0.0433 | 5–1 | 0.219 |
| chain | same_function_coarse | 25 | 2.190 | 0.251 | 15–10 | 0.424 | 6–0 | 0.0312 |
| operation | same_function | 32 | 1.333 | 0.969 | 16–16 | 1 | 7–3 | 0.344 |
| operation | same_function_coarse | 37 | 1.306 | 1.047 | 15–22 | 0.324 | 7–3 | 0.344 |
| source | same_function | 151 | 1.014 | 0.578 | 74–77 | 0.871 | 8–2 | 0.109 |
| source | same_function_coarse | 200 | 1.171 | 0.553 | 110–90 | 0.179 | 9–1 | 0.0215 |
| task | same_function | 18 | 1.516 | 0.383 | 12–6 | 0.238 | 7–2 | 0.18 |
| task | same_function_coarse | 18 | 1.516 | 0.375 | 13–5 | 0.0963 | 8–1 | 0.0391 |
| all | same_function | 226 | 1.230 | 0.587 | 120–106 | 0.387 | 8–2 | 0.109 |
| all | same_function_coarse | 280 | 1.302 | 0.580 | 153–127 | 0.135 | 9–1 | 0.0215 |

- groups by status: evaluated 283, no functional match 192
