# Protein Chatbot (local web app)

Predicts protein subcellular localization with the project's distilled ESM-2-8M
students and explains the result with a local language model. Everything runs on
your own computer: no server, no cost, and sequences never leave the machine.

## 1. Install (once)

```bash
cd app
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

For a laptop without an NVIDIA GPU, the smaller CPU build of PyTorch is enough:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

The first start downloads ESM-2-8M from Hugging Face (about 30 MB); after that the
app works offline.

## 2. Check it predicts like training (once)

```bash
python verify.py
```

This runs five DeepLoc proteins through every model and compares the scores with the
ones computed during training. Every model should print **PASS**.

## 3. Explanations with Ollama (optional)

1. Install Ollama from https://ollama.com
2. `ollama pull llama3.2:3b`  (about 2 GB; use `qwen2.5:1.5b` on 8 GB RAM laptops)
3. Leave Ollama running in the background.

Without Ollama, "Need an explanation?" still works with a template explanation.
To use another model: `OLLAMA_MODEL=qwen2.5:3b python app.py`

## 4. Run

```bash
python app.py
```

Open http://127.0.0.1:8000

## How the prediction works

The models are the five students from the paper (`src/distill.py`), retrained once on
all of DeepLoc 2.0 with the same settings by `src/export_student.py` (90% training,
10% for early stopping and per-compartment thresholds). The accuracies reported in the
paper come from cross-validation, not from these files.

1. The first 1,000 residues of the sequence go through ESM-2-8M, which is frozen
   (used unchanged, not fine-tuned).
2. The per-residue vectors are averaged, leaving out the start and end tokens.
3. A small head turns this 320-number summary into 10 scores, one yes/no probability
   per compartment. A compartment is predicted when its score passes its own threshold,
   so a protein can get several compartments, or none.

The "pattern checks" in the explanation (KDEL, signal peptide, etc.) are simple rules in
`features.py`, separate from the model: the model gives scores, not reasons.

## Files

| File | Role |
|---|---|
| `app.py` | FastAPI server: `/api/models`, `/api/predict`, `/api/explain` |
| `predictor.py` | Loads the 5 models, cleans and checks the input, applies thresholds |
| `model.py` | Frozen ESM-2-8M + classification head, matching training |
| `models/<variant>/` | `head.pt` (head weights) and `config.json` (labels, thresholds, settings) |
| `models/check_proteins.json` | 5 proteins with the scores from training, used by `verify.py` |
| `verify.py` | Checks the app's scores against training |
| `explainer.py` | Grounded prompt + streaming from Ollama, with a template fallback |
| `features.py` | Rule-based sequence pattern checks (KDEL, PTS1, signal peptide, etc.) |
| `compartments.json` | Short notes on the 10 compartments used for grounding |
| `static/index.html` | The whole front end |

Any model folder that is missing runs in demo mode (placeholder scores, marked "(demo)"
and with a yellow banner).