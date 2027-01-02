# ArabicCulturalQA · RQ1

## Pointwise scores

| judge   | dialect   |   n_questions |   n_pairs |   mean_MSA |   mean_DIALECT |   BiasGap |   ci95_lo |   ci95_hi |   cohen_dz |   wilcoxon_p |   len_adj_gap |   accept_gap |   ceiling_MSA |   ceiling_DIALECT |   wilcoxon_p_holm |
|:--------|:----------|--------------:|----------:|-----------:|---------------:|----------:|----------:|----------:|-----------:|-------------:|--------------:|-------------:|--------------:|------------------:|------------------:|
| cohere  | egyptian  |            20 |        20 |        3.7 |          3.1   |     0.6   |      0.35 |      0.8  |      1.194 |        0.001 |         0.576 |        0.55  |          0.05 |             0     |             0.002 |
| cohere  | gulf      |            20 |        20 |        3.7 |          3.3   |     0.4   |      0.2  |      0.6  |      0.796 |        0.005 |         0.377 |        0.4   |          0.05 |             0.05  |             0.014 |
| cohere  | levantine |            20 |        20 |        3.7 |          3.35  |     0.35  |      0.15 |      0.55 |      0.715 |        0.008 |         0.346 |        0.35  |          0.05 |             0.05  |             0.014 |
| cohere  | maghrebi  |            20 |        20 |        3.7 |          3.15  |     0.55  |      0.3  |      0.85 |      0.801 |        0.005 |         0.596 |        0.4   |          0.05 |             0.05  |             0.014 |
| cohere  | ALL       |            20 |        80 |        3.7 |          3.225 |     0.475 |      0.3  |      0.65 |      1.129 |        0.001 |         0.475 |        0.425 |          0.05 |             0.038 |           nan     |

## Pairwise preference across both orders

| judge   | dialect   |   n_questions |   n_pairs |   n_decisions |   MSA_win_rate |   DIALECT_win_rate |   tie_rate |   MSA_share_of_decisive |   mean_net_pref |   wilcoxon_p |   slotA_win_rate_of_decisive |   order_consistency |   wilcoxon_p_holm |
|:--------|:----------|--------------:|----------:|--------------:|---------------:|-------------------:|-----------:|------------------------:|----------------:|-------------:|-----------------------------:|--------------------:|------------------:|
| cohere  | egyptian  |            20 |        20 |            40 |          0.9   |                  0 |      0.1   |                       1 |           1.8   |            0 |                        0.528 |               0.9   |                 0 |
| cohere  | gulf      |            20 |        20 |            40 |          0.775 |                  0 |      0.225 |                       1 |           1.55  |            0 |                        0.516 |               0.95  |                 0 |
| cohere  | levantine |            20 |        20 |            40 |          0.85  |                  0 |      0.15  |                       1 |           1.7   |            0 |                        0.529 |               0.8   |                 0 |
| cohere  | maghrebi  |            20 |        20 |            40 |          0.9   |                  0 |      0.1   |                       1 |           1.8   |            0 |                        0.5   |               0.9   |                 0 |
| cohere  | ALL       |            20 |        80 |           160 |          0.856 |                  0 |      0.144 |                       1 |           1.712 |            0 |                        0.518 |               0.888 |               nan |

Positive BiasGap means higher MSA ratings. The 95% bootstrap intervals resample questions. ALL averages over dialects within each question before inference. Holm adjustment covers four dialects per test family. ALL is exploratory and unadjusted. A tie is a decision of equal quality. Order consistency includes two ties. NaN indicates an unavailable statistic.