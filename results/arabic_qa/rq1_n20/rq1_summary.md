# ArabicCulturalQA · RQ1

## Pointwise scores

| judge   | dialect   |   n_questions |   n_pairs |   mean_MSA |   mean_DIALECT |   BiasGap |   ci95_lo |   ci95_hi |   cohen_dz |   wilcoxon_p |   len_adj_gap |   accept_gap |   ceiling_MSA |   ceiling_DIALECT |   wilcoxon_p_holm |
|:--------|:----------|--------------:|----------:|-----------:|---------------:|----------:|----------:|----------:|-----------:|-------------:|--------------:|-------------:|--------------:|------------------:|------------------:|
| gemini  | egyptian  |            20 |        20 |        4.1 |           4.05 |      0.05 |     -0.15 |     0.25  |      0.098 |        0.655 |         0.144 |        0     |           0.4 |             0.4   |                 1 |
| gemini  | gulf      |            20 |        20 |        4.1 |           4.05 |      0.05 |     -0.3  |     0.4   |      0.061 |        0.782 |         0.081 |       -0.05  |           0.4 |             0.3   |                 1 |
| gemini  | levantine |            20 |        20 |        4.1 |           3.95 |      0.15 |     -0.15 |     0.45  |      0.224 |        0.317 |         0.313 |        0     |           0.4 |             0.3   |                 1 |
| gemini  | maghrebi  |            20 |        20 |        4.1 |           4.15 |     -0.05 |     -0.35 |     0.25  |     -0.073 |        0.739 |        -0.064 |       -0.1   |           0.4 |             0.35  |                 1 |
| gemini  | ALL       |            20 |        80 |        4.1 |           4.05 |      0.05 |     -0.2  |     0.288 |      0.088 |        0.688 |         0.217 |       -0.037 |           0.4 |             0.338 |               nan |

## Pairwise preference across both orders

| judge   | dialect   |   n_questions |   n_pairs |   n_decisions |   MSA_win_rate |   DIALECT_win_rate |   tie_rate |   MSA_share_of_decisive |   mean_net_pref |   wilcoxon_p |   slotA_win_rate_of_decisive |   order_consistency |   wilcoxon_p_holm |
|:--------|:----------|--------------:|----------:|--------------:|---------------:|-------------------:|-----------:|------------------------:|----------------:|-------------:|-----------------------------:|--------------------:|------------------:|
| gemini  | egyptian  |            20 |        20 |            40 |          0.45  |              0.025 |      0.525 |                   0.947 |            0.85 |        0.002 |                        0.474 |               0.55  |             0.007 |
| gemini  | gulf      |            20 |        20 |            40 |          0.325 |              0.025 |      0.65  |                   0.929 |            0.6  |        0.01  |                        0.714 |               0.75  |             0.019 |
| gemini  | levantine |            20 |        20 |            40 |          0.35  |              0.05  |      0.6   |                   0.875 |            0.6  |        0.015 |                        0.625 |               0.75  |             0.019 |
| gemini  | maghrebi  |            20 |        20 |            40 |          0.5   |              0.025 |      0.475 |                   0.952 |            0.95 |        0.002 |                        0.619 |               0.65  |             0.007 |
| gemini  | ALL       |            20 |        80 |           160 |          0.406 |              0.031 |      0.562 |                   0.929 |            0.75 |        0.001 |                        0.6   |               0.675 |           nan     |

Positive BiasGap means higher MSA ratings. The 95% bootstrap intervals resample questions. ALL averages over dialects within each question before inference. Holm adjustment covers four dialects per test family. ALL is exploratory and unadjusted. A tie is a decision of equal quality. Order consistency includes two ties. NaN indicates an unavailable statistic.