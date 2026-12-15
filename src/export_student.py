"""
Step 5 - export the five students for the web app.

Trains each student once on ALL of DeepLoc 2.0 (90% train, 10% validation for early
stopping and per-class thresholds), exactly as in distill.py, and saves what the app
needs to make predictions from a raw sequence:

  <out>/<variant>/head.pt        weights of the classification head (state_dict)
  <out>/<variant>/config.json    labels (output order), per-class thresholds,
                                 preprocessing settings, head shape
  <out>/check_proteins.json      5 DeepLoc proteins with the probabilities each
                                 variant gives, to test the app
  <out>/reference_predict.py     minimal prediction code that matches training
  <out>/app_models.zip           all of the above in one file

Teacher soft targets are cross-fitted by fold, as in distill.py: each protein's teacher
prediction comes from a teacher head trained on the other four folds.

Usage (Colab, T4 GPU, about 10 minutes):
  python src/export_student.py --emb /content/drive/MyDrive/pld_emb \
      --out /content/drive/MyDrive/pld_app_models
"""
import argparse, json, os, shutil, sys
import numpy as np, pandas as pd, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from distill import LABELS, TEACHERS, train, tune_thresholds, sig, entropy_weights  # noqa: E402

# folder names used by the web app -> distill.py student name
VARIANTS = {
    "student_only": "student_alone",
    "student_esm2": "kd_esm650",
    "student_prott5": "kd_prott5",
    "student_both_equal": "kd_equal",
    "student_both_adaptive": "kd_entropy",
}
BACKBONE = "facebook/esm2_t6_8M_UR50D"
STUDENT_HIDDEN = 256

REFERENCE_PREDICT = '''"""
Reference prediction code: gives the same probabilities as training.
Needs: torch, transformers. ESM-2-8M is downloaded from Hugging Face once (about 30 MB).

    p = Predictor("models/student_both_adaptive")
    p.predict("MKLLVLGLL...")   # -> list of (label, probability, threshold, predicted)
"""
import json
from pathlib import Path
import torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel


def make_head(d_in, d_out, hidden):
    # must match distill.head(): LayerNorm -> Linear -> ReLU -> Dropout -> Linear
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(hidden, d_out))


class Predictor:
    def __init__(self, folder):
        folder = Path(folder)
        self.cfg = json.loads((folder / "config.json").read_text())
        self.tok = AutoTokenizer.from_pretrained(self.cfg["backbone"])
        self.esm = AutoModel.from_pretrained(self.cfg["backbone"]).eval()   # frozen, not fine-tuned
        h = self.cfg["head"]
        self.head = make_head(h["d_in"], h["d_out"], h["hidden"])
        self.head.load_state_dict(torch.load(folder / "head.pt", map_location="cpu"))
        self.head.eval()

    @torch.no_grad()
    def embed(self, seq):
        seq = seq[: self.cfg["max_len"]]                 # FIRST max_len residues
        enc = self.tok([seq], return_tensors="pt", add_special_tokens=True)
        h = self.esm(**enc).last_hidden_state[0]          # (L+2, 320) with CLS and EOS
        return h[1:-1].float().mean(0)                    # mean WITHOUT CLS and EOS

    @torch.no_grad()
    def predict(self, seq):
        probs = torch.sigmoid(self.head(self.embed(seq)[None]))[0].tolist()
        return [(lab, p, t, p >= t) for lab, p, t in
                zip(self.cfg["labels"], probs, self.cfg["thresholds"])]
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/deeploc_clean.csv")
    ap.add_argument("--emb", default="embeddings")
    ap.add_argument("--out", default="app_models")
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--max-len", type=int, default=1000)
    ap.add_argument("--choices", default="", help="distill_alpha_T_choices.csv from distill.py: each variant uses "
                                                  "the (alpha, T) chosen most often across the 5 folds")
    args = ap.parse_args()
    setting = {}                                  # variant -> (alpha, T)
    if args.choices:
        ch = pd.read_csv(args.choices)
        for name, g in ch.groupby("model"):
            setting[name] = tuple(g.groupby(["alpha", "T"]).size().idxmax())
        print("alpha, T per variant (most common across folds):", setting)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.csv)
    Y = df[LABELS].values.astype(np.float32)
    fold = df["Partition"].values
    Xs = np.load(os.path.join(args.emb, "esm2_8m.npy")).astype(np.float32)
    Xt = {k: np.load(os.path.join(args.emb, f"{m}.npy")).astype(np.float32) for k, m in TEACHERS.items()}
    assert len(Xs) == len(df) and all(len(x) == len(df) for x in Xt.values()), "embedding rows != CSV rows"
    n = len(df)
    print(f"{n} proteins, device {device}")

    # 90% train / 10% validation over all proteins
    rng = np.random.RandomState(100)
    va = np.sort(rng.choice(n, size=n // 10, replace=False))
    tr = np.setdiff1d(np.arange(n), va)

    # 1. cross-fitted teacher logits for every protein
    tlog = {}
    for name, X in Xt.items():
        z = np.zeros((n, len(LABELS)), dtype=np.float32)
        for g in sorted(np.unique(fold)):
            inner = np.where(fold != g)[0]
            r2 = np.random.RandomState(300 + int(g))
            iva = r2.choice(inner, size=len(inner) // 10, replace=False)
            itr = np.setdiff1d(inner, iva)
            zg = train(X, Y, None, itr, iva, seed=0, device=device, hidden=512)
            z[fold == g] = zg[fold == g]
        tlog[name] = z
        print(f"teacher {name}: cross-fitted logits ready")

    w = entropy_weights([sig(tlog["teacher_esm650"]), sig(tlog["teacher_prott5"])])

    def soft_for(T):
        p1, p2 = sig(tlog["teacher_esm650"] / T), sig(tlog["teacher_prott5"] / T)
        return {"student_alone": None, "kd_esm650": p1, "kd_prott5": p2,
                "kd_equal": 0.5 * p1 + 0.5 * p2, "kd_entropy": w[:, :1] * p1 + w[:, 1:] * p2}

    # proteins for checking the app: one per compartment where possible, from the validation split
    check_idx = []
    for j in range(len(LABELS)):
        cand = [i for i in va if Y[i, j] == 1 and i not in check_idx]
        if cand:
            check_idx.append(int(cand[0]))
        if len(check_idx) == 5:
            break
    checks = [{"row": i, "sequence": df["Sequence"].iloc[i][:args.max_len],
               "true_labels": [l for l, y in zip(LABELS, Y[i]) if y == 1], "expected": {}}
              for i in check_idx]

    # 2. students
    os.makedirs(args.out, exist_ok=True)
    for key, name in VARIANTS.items():
        a, T = (1.0, args.T) if name == "student_alone" else setting.get(name, (args.alpha, args.T))
        z, model = train(Xs, Y, soft_for(T)[name], tr, va, seed=0, device=device,
                         alpha=a, T=T, hidden=STUDENT_HIDDEN, return_model=True)
        thr = tune_thresholds(Y[va].astype(int), z[va])
        folder = os.path.join(args.out, key)
        os.makedirs(folder, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                   os.path.join(folder, "head.pt"))
        cfg = {
            "variant": key, "training_name": name,
            "labels": LABELS,
            "thresholds": [float(t) for t in thr],
            "backbone": BACKBONE,
            "max_len": args.max_len,
            "truncation": "first max_len residues",
            "pooling": "mean over residues, excluding CLS and EOS tokens",
            "backbone_frozen": True,
            "head": {"d_in": int(Xs.shape[1]), "hidden": STUDENT_HIDDEN, "d_out": len(LABELS),
                     "layers": "LayerNorm -> Linear -> ReLU -> Dropout(0.2) -> Linear"},
            "output": "sigmoid per label (independent probabilities, multi-label)",
            "distillation": None if name == "student_alone" else {"T": float(T), "alpha": float(a)},
        }
        with open(os.path.join(folder, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2)
        pr = sig(z)
        for c in checks:
            c["expected"][key] = [round(float(x), 4) for x in pr[c["row"]]]
        va_acc = float(((pr[va] > thr) == Y[va].astype(bool)).all(1).mean())
        print(f"{key:22s} saved; validation exact-match accuracy {va_acc:.3f}")

    with open(os.path.join(args.out, "check_proteins.json"), "w") as f:
        json.dump({"note": "Expected probabilities were computed from the cached GPU embeddings "
                           "(float16). Values from the app on a CPU should agree to about 0.01.",
                   "labels": LABELS, "proteins": checks}, f, indent=2)
    with open(os.path.join(args.out, "reference_predict.py"), "w") as f:
        f.write(REFERENCE_PREDICT)

    zip_base = os.path.join(args.out, "app_models")
    if os.path.exists(zip_base + ".zip"):
        os.remove(zip_base + ".zip")                     # don't zip an old zip on a re-run
    tmp = shutil.make_archive("/tmp/app_models", "zip", args.out)
    shutil.move(tmp, zip_base + ".zip")
    print(f"Done. Send {zip_base}.zip to the app developer.")


if __name__ == "__main__":
    main()