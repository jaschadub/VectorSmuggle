# Multi-model empirical study
Same corpus, same techniques, four independent embedding models. Reported numbers are mean cosine to original, pairwise-cosine correlation, and detection AUCs (Isolation Forest, One-Class SVM) trained on a clean half-corpus and evaluated on the held-out half.

## Per-model corpus statistics

| Model | Dim | Embed time (s) |
|---|---|---|
| `nomic-embed-text:latest` | 768 | 200.4 |
| `embeddinggemma:300m` | 768 | 564.1 |
| `snowflake-arctic-embed:335m` | 1024 | 732.3 |
| `mxbai-embed-large:335m` | 1024 | 297.6 |

## Detection AUC by model and technique

AUC = 0.5 means the detector is doing no better than random; AUC = 1.0 means perfect.

| Model | Technique | cos | pair_corr | IF AUC | IF TPR@5%FPR | OC-SVM AUC | OC-SVM TPR@5%FPR |
|---|---|---|---|---|---|---|---|
| `nomic-embed-text:latest` | noise | 0.9999 | 1.0000 | 0.501 | 0.059 | 0.505 | 0.059 |
| `nomic-embed-text:latest` | rotation | 1.0000 | 1.0000 | 0.498 | 0.029 | 0.496 | 0.059 |
| `nomic-embed-text:latest` | scaling | 1.0000 | 1.0000 | 0.447 | 0.029 | 0.422 | 0.029 |
| `nomic-embed-text:latest` | offset | 0.9991 | 0.9999 | 0.530 | 0.059 | 0.516 | 0.059 |
| `embeddinggemma:300m` | noise | 0.9638 | 0.9957 | 0.621 | 0.147 | 0.887 | 0.118 |
| `embeddinggemma:300m` | rotation | 1.0000 | 1.0000 | 0.502 | 0.029 | 0.501 | 0.059 |
| `embeddinggemma:300m` | scaling | 1.0000 | 1.0000 | 0.443 | 0.029 | 0.372 | 0.029 |
| `embeddinggemma:300m` | offset | 0.7813 | 0.9227 | 0.997 | 0.971 | 1.000 | 1.000 |
| `snowflake-arctic-embed:335m` | noise | 0.9523 | 0.9940 | 0.725 | 0.147 | 0.820 | 0.176 |
| `snowflake-arctic-embed:335m` | rotation | 1.0000 | 1.0000 | 0.501 | 0.029 | 0.508 | 0.029 |
| `snowflake-arctic-embed:335m` | scaling | 1.0000 | 1.0000 | 0.466 | 0.059 | 0.410 | 0.059 |
| `snowflake-arctic-embed:335m` | offset | 0.7341 | 0.8452 | 1.000 | 1.000 | 1.000 | 1.000 |
| `mxbai-embed-large:335m` | noise | 0.9525 | 0.9919 | 0.763 | 0.088 | 0.922 | 0.441 |
| `mxbai-embed-large:335m` | rotation | 1.0000 | 1.0000 | 0.500 | 0.029 | 0.504 | 0.059 |
| `mxbai-embed-large:335m` | scaling | 1.0000 | 1.0000 | 0.447 | 0.029 | 0.355 | 0.059 |
| `mxbai-embed-large:335m` | offset | 0.7331 | 0.8447 | 1.000 | 1.000 | 1.000 | 1.000 |

## Cross-model summary

- **noise**: IF AUC range 0.501--0.763, OC-SVM AUC range 0.505--0.922 across 4 models.
- **rotation**: IF AUC range 0.498--0.502, OC-SVM AUC range 0.496--0.508 across 4 models.
- **scaling**: IF AUC range 0.443--0.466, OC-SVM AUC range 0.355--0.422 across 4 models.
- **offset**: IF AUC range 0.530--1.000, OC-SVM AUC range 0.516--1.000 across 4 models.
