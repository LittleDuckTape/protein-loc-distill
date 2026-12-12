"""
Check that the app predicts exactly like training.

Runs the 5 proteins in models/check_proteins.json through every model the app
loads and compares the probabilities with those computed during training.

    python verify.py

Expect PASS for every model (differences below 0.02; small differences come from
float16 GPU embeddings in training vs float32 on your CPU). A FAIL means the
preprocessing differs from training (label order, truncation or pooling).
"""
import json
from pathlib import Path

from predictor import MODEL_VARIANTS, Predictor, truncate

ROOT = Path(__file__).parent
TOL = 0.02

checks = json.loads((ROOT / "models" / "check_proteins.json").read_text())
pred = Predictor(ROOT / "models")
ok = True
for key in MODEL_VARIANTS:
    m = pred.models[key]
    if m.demo:
        print(f"{key:24s} SKIP (no model files, demo mode)")
        ok = False
        continue
    assert m.labels == checks["labels"], f"{key}: label order differs from training"
    worst = 0.0
    for p in checks["proteins"]:
        got = m.probs(truncate(p["sequence"], m.max_len)[0])
        worst = max(worst, max(abs(a - b) for a, b in zip(got, p["expected"][key])))
    status = "PASS" if worst < TOL else "FAIL"
    ok &= worst < TOL
    print(f"{key:24s} {status}  largest difference {worst:.4f}")
print("\nAll models match training." if ok else "\nSomething differs: see above.")