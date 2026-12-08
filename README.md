# Distributed Multi-Teacher Knowledge Distillation for Protein Subcellular Localization

Final project for Computational Biology, Artificial Intelligence, Distributed Systems
and Research Methodology (BINUS, Odd Semester 2026/2027).
Irene Angelina · Farrell Raffelino Sunarman

Two large protein language models (ESM-2-650M and ProtT5-XL) act as teachers on
separate worker nodes. A small student (ESM-2-8M) learns from the true labels and
from the teachers' confidence-weighted soft targets, then runs inside an educational
web app.

## Status

| Part | Status |
|---|---|
| Data preparation (`src/prepare_data.py`) | Done for DeepLoc 2.0. HPA test set not yet |
| Student-alone baseline (`src/baseline_student.py`) | Done (preliminary, 3,000 proteins) |
| Embedding cache for student and teachers (`src/embed.py`) | Done: 28,303 proteins, 3 models |
| Teacher heads, distillation and statistics, RQ1–RQ2 (`src/distill.py`) | Done: see `results/tuned` (main) and `results/fixed` (ablation) |
| Distributed teacher serving, scaling and failure tests (RQ3–RQ4) | Code ready (`src/distributed/`, see [DISTRIBUTED.md](DISTRIBUTED.md)); single-node speed measured (`results/timing`) |
| Web app and chatbot | Not started |

## Results so far

DeepLoc 2.0 SwissProt set (28,303 proteins, 10 compartments), each of the 5 homology folds
used once as the test fold, 3 seeds per student. The student is a classification head on
frozen ESM-2-8M embeddings; T = 2, α = 0.5; per-class decision thresholds tuned on a
validation split (`results/tuned`).

| Model | Accuracy | Macro-F1 | MCC |
|---|---|---|---|
| Student alone | 0.430 ± 0.024 | 0.545 ± 0.009 | 0.491 ± 0.010 |
| KD: ESM-2-650M | 0.430 ± 0.021 | 0.556 ± 0.013 | 0.503 ± 0.016 |
| KD: ProtT5 | 0.435 ± 0.023 | 0.554 ± 0.012 | 0.502 ± 0.015 |
| KD: both teachers, equal weights | 0.435 ± 0.017 | 0.555 ± 0.010 | 0.505 ± 0.016 |
| KD: both teachers, entropy weights | 0.441 ± 0.024 | 0.559 ± 0.010 | 0.507 ± 0.015 |
| Teacher ESM-2-650M (upper bound) | 0.536 ± 0.021 | 0.640 ± 0.007 | 0.601 ± 0.011 |
| Teacher ProtT5 (upper bound) | 0.550 ± 0.015 | 0.645 ± 0.009 | 0.608 ± 0.011 |

- Distillation improves the student: entropy-weighted multi-teacher KD vs student alone,
  +0.014 macro-F1 (paired t-test across folds, p = 0.0006); largest gains on rare
  compartments (lysosome/vacuole, Golgi apparatus).
- RQ1 (multi- vs single-teacher) and RQ2 (entropy vs equal weighting): small positive
  differences, not significant at the fold level (p ≥ 0.06).
- With a fixed threshold of 0.5 (`results/fixed`), distillation shows no macro-F1 gain:
  its benefit on rare classes is hidden by the default cut-off.
- Single-GPU embedding speed on a Tesla T4 (`results/timing`): ESM-2-8M 251.5 proteins/s,
  ESM-2-650M 17.8, ProtT5 10.1. The teachers are the bottleneck that the distributed
  system targets.

Full statistics, McNemar tests and per-compartment F1: `results/tuned/distill_stats.txt`.

## Run

```bash
pip install -r requirements.txt
python src/prepare_data.py                       # DeepLoc 2.0 -> data/deeploc_clean.csv
python src/baseline_student.py                   # quick student-alone baseline

# cache embeddings once per model (GPU; resumes if interrupted)
python src/embed.py --model esm2_8m   --out embeddings
python src/embed.py --model esm2_650m --out embeddings
python src/embed.py --model prott5    --out embeddings

# teacher heads, 5 students x 5 folds x 3 seeds, t-tests, McNemar, figure
python src/distill.py --emb embeddings --thresholds tuned --out results/tuned   # main results
python src/distill.py --emb embeddings --out results/fixed                      # ablation, threshold 0.5
```

On Google Colab, save embeddings to Google Drive (`--out /content/drive/MyDrive/pld_emb`) so they
survive a disconnect. On a Tesla T4, embedding takes about 2 min (ESM-2-8M), 27 min (ESM-2-650M)
and 47 min (ProtT5); each `distill.py` run takes about 10–15 min.

If the DeepLoc download fails, download the SwissProt CSV from the DeepLoc 2.0 website and run
`python src/prepare_data.py --csv path/to/file.csv`.

### Docker

```bash
docker build -t protein-loc .
docker run --rm -v "$PWD/results:/app/results" -v "$PWD/data:/app/data" protein-loc
```

## Layout

```
src/prepare_data.py       data download, cleaning, statistics, charts
src/baseline_student.py   ESM-2-8M embeddings + logistic regression baseline
src/embed.py              cached mean-pooled embeddings (ESM-2-8M, ESM-2-650M, ProtT5)
src/distill.py            teacher heads, distillation variants, statistics, figure
src/distributed/          coordinator, teacher workers (Redis), sweep and analysis for RQ3-RQ4
results/baseline/         milestone data statistics and preliminary baseline
results/tuned/            distillation results, per-class thresholds (main)
results/fixed/            distillation results, threshold 0.5 (ablation)
results/timing/           single-GPU embedding speed per model
data/, embeddings/        datasets and cached embeddings (not committed)
Dockerfile                same environment on every node
docker-compose.yml        local demo: Redis + 2 worker containers + coordinator
DISTRIBUTED.md            how to run the distributed experiments on Colab and Kaggle
```

## Data and models

- DeepLoc 2.0 SwissProt dataset (Thumuluri et al., 2022), 5 homology-partitioned folds
- ESM-2 (Lin et al., 2023): `facebook/esm2_t6_8M_UR50D` (student), `facebook/esm2_t33_650M_UR50D` (teacher)
- ProtT5 (Elnaggar et al., 2022): `Rostlab/prot_t5_xl_half_uniref50-enc` (teacher)