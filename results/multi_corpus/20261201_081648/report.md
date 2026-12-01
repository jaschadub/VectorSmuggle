# Cross-corpus empirical study

Same model (`nomic-embed-text:latest`), same techniques, three independent corpora. Reported numbers are mean cosine to original, pairwise-cosine correlation, and detection AUCs (Isolation Forest, One-Class SVM) trained on a clean half-corpus and evaluated on the held-out half. The cross-corpus point: if a row's AUC stays at chance (~0.5) across all three corpora, the rotation/noise/scaling/offset finding is not an artifact of the small synthetic sample corpus.

## Per-corpus statistics

| Corpus | n chunks | Dim | Embed time (s) |
|---|---|---|---|
| `sample` | 68 | 768 | 0.0 |
| `nfcorpus` | 16763 | 768 | 0.0 |
| `quora` | 10002 | 768 | 0.3 |

## Detection AUC by corpus and technique

AUC = 0.5 means the detector is doing no better than random; AUC = 1.0 means perfect.

| Corpus | Technique | cos | pair_corr | IF AUC | IF TPR@5%FPR | OC-SVM AUC | OC-SVM TPR@5%FPR |
|---|---|---|---|---|---|---|---|
| `nfcorpus` | noise | 0.9999 | nan | 0.500 | 0.050 | 0.501 | 0.050 |
| `nfcorpus` | rotation | 1.0000 | nan | 0.500 | 0.050 | 0.500 | 0.050 |
| `nfcorpus` | scaling | 1.0000 | nan | 0.394 | 0.057 | 0.361 | 0.080 |
| `nfcorpus` | offset | 0.9992 | nan | 0.505 | 0.050 | 0.507 | 0.052 |
| `quora` | noise | 0.9999 | nan | 0.501 | 0.048 | 0.501 | 0.049 |
| `quora` | rotation | 1.0000 | nan | 0.500 | 0.050 | 0.500 | 0.050 |
| `quora` | scaling | 1.0000 | nan | 0.349 | 0.085 | 0.322 | 0.139 |
| `quora` | offset | 0.9993 | nan | 0.504 | 0.050 | 0.508 | 0.053 |
| `sample` | noise | 0.9999 | nan | 0.501 | 0.059 | 0.505 | 0.059 |
| `sample` | rotation | 1.0000 | nan | 0.498 | 0.029 | 0.496 | 0.059 |
| `sample` | scaling | 1.0000 | nan | 0.447 | 0.029 | 0.422 | 0.029 |
| `sample` | offset | 0.9991 | nan | 0.530 | 0.059 | 0.516 | 0.059 |

## Cross-corpus summary

- **noise**: IF AUC range 0.500--0.501, OC-SVM AUC range 0.501--0.505 across 3 corpora.
- **rotation**: IF AUC range 0.498--0.500, OC-SVM AUC range 0.496--0.500 across 3 corpora.
- **scaling**: IF AUC range 0.349--0.447, OC-SVM AUC range 0.322--0.422 across 3 corpora.
- **offset**: IF AUC range 0.504--0.530, OC-SVM AUC range 0.507--0.516 across 3 corpora.
