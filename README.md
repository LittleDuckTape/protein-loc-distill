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
| Embedding cache for student and teachers (`src/embed.py`) | Ready |
| Teacher heads + distillation + statistics, RQ1–RQ2 (`src/distill.py`) | Ready |
| Distributed teacher serving, scaling and failure tests (RQ3–RQ4) | Not started |
| Web app and chatbot | Not started |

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
python src/distill.py --emb embeddings --out results
```

On Google Colab, save embeddings to Google Drive (`--out /content/drive/MyDrive/pld_emb`) so they
survive a disconnect.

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
data/                     datasets and cached embeddings (not committed)
results/                  charts and metrics
Dockerfile                same environment on every node
```

## Data and models

- DeepLoc 2.0 SwissProt dataset (Thumuluri et al., 2022), 5 homology-partitioned folds
- ESM-2 (Lin et al., 2023): `facebook/esm2_t6_8M_UR50D` (student), `facebook/esm2_t33_650M_UR50D` (teacher)
- ProtT5 (Elnaggar et al., 2022): `Rostlab/prot_t5_xl_half_uniref50-enc` (teacher)