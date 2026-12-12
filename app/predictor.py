"""
Loads the five student variants and runs predictions.

Each variant lives in models/<key>/ with (made by src/export_student.py in the repo):
    head.pt       weights of the classification head on frozen ESM-2-8M
    config.json   labels (output order), per-class thresholds, max_len, backbone, head shape

If a folder is missing, that variant runs in DEMO mode: fake, deterministic
scores so the interface can be built and tested before training is exported.
Demo results are clearly flagged in the UI.
"""
import hashlib
import json
import random
from pathlib import Path

MODEL_VARIANTS = {
    "student_only":          "Student only",
    "student_esm2":          "Student + ESM-2",
    "student_prott5":        "Student + ProtT5",
    "student_both_equal":    "Student + both (equal weights)",
    "student_both_adaptive": "Student + both (entropy-weighted)",
}
DEFAULT_VARIANT = "student_both_adaptive"

DEFAULT_LABELS = [
    "Cytoplasm", "Nucleus", "Extracellular", "Cell membrane", "Mitochondrion",
    "Plastid", "Endoplasmic reticulum", "Lysosome/Vacuole", "Golgi apparatus",
    "Peroxisome",
]

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYXBZUO")


def clean_sequence(raw: str) -> str:
    """Accepts a raw sequence or FASTA text; returns an uppercase sequence."""
    lines = [ln.strip() for ln in (raw or "").strip().splitlines()]
    seq = "".join(ln for ln in lines if ln and not ln.startswith(">"))
    seq = "".join(seq.split()).upper().rstrip("*")
    if not seq:
        raise ValueError("Please enter a protein sequence.")
    bad = sorted(set(seq) - VALID_AA)
    if bad:
        raise ValueError(
            "The sequence contains characters that are not amino acids: "
            + ", ".join(bad))
    if len(seq) < 10:
        raise ValueError("The sequence is too short (minimum 10 residues).")
    return seq


def truncate(seq: str, max_len: int):
    """Keep the FIRST max_len residues, exactly as in training (DeepLoc 2.0 convention)."""
    if len(seq) <= max_len:
        return seq, False
    return seq[:max_len], True


def _thresholds(cfg_threshold, n):
    if isinstance(cfg_threshold, list):
        return [float(t) for t in cfg_threshold]
    return [float(cfg_threshold)] * n


class DemoModel:
    demo = True

    def __init__(self, key):
        self.key = key
        self.labels = DEFAULT_LABELS
        self.thresholds = [0.5] * len(self.labels)
        self.max_len = 1000

    def probs(self, seq):
        seed = int(hashlib.sha256((self.key + seq).encode()).hexdigest(), 16)
        rng = random.Random(seed)
        p = [0.4 * rng.random() ** 2 for _ in self.labels]
        p[rng.randrange(len(p))] = 0.55 + 0.4 * rng.random()   # one confident label
        return p


class RealModel:
    demo = False

    def __init__(self, folder: Path):
        import torch
        from model import get_backbone, make_head

        self.torch = torch
        cfg = json.loads((folder / "config.json").read_text())
        self.labels = cfg.get("labels", DEFAULT_LABELS)
        self.thresholds = _thresholds(cfg.get("thresholds", cfg.get("threshold", 0.5)),
                                      len(self.labels))
        self.max_len = int(cfg.get("max_len", 1000))
        self.backbone = get_backbone(cfg.get("backbone", "facebook/esm2_t6_8M_UR50D"))
        h = cfg["head"]
        self.head = make_head(h["d_in"], h["d_out"], h["hidden"])
        self.head.load_state_dict(torch.load(folder / "head.pt", map_location="cpu"))
        self.head.eval()

    def probs(self, seq):
        return self.probs_from_embedding(self.backbone.embed(seq))

    def probs_from_embedding(self, emb):
        torch = self.torch
        with torch.no_grad():
            logits = self.head(emb[None])
        return torch.sigmoid(logits)[0].tolist()


class Predictor:
    def __init__(self, models_dir: Path):
        self.models = {}
        for key in MODEL_VARIANTS:
            folder = models_dir / key
            if (folder / "head.pt").exists() and (folder / "config.json").exists():
                try:
                    self.models[key] = RealModel(folder)
                    print(f"[models] loaded {key}")
                    continue
                except Exception as e:                       # noqa: BLE001
                    print(f"[models] FAILED to load {key}: {e}")
            print(f"[models] {key}: no checkpoint, using DEMO scores")
            self.models[key] = DemoModel(key)

    def list_models(self):
        return [{"key": k, "name": n, "demo": self.models[k].demo}
                for k, n in MODEL_VARIANTS.items()]

    def variants_predicted(self, seq: str):
        """Predicted compartments from every variant. The variants share one frozen
        backbone, so the sequence is embedded once and only the small heads are re-run."""
        out, embeddings = {}, {}
        for key, m in self.models.items():
            used, _ = truncate(seq, m.max_len)
            if isinstance(m, RealModel):
                k = (id(m.backbone), used)
                if k not in embeddings:
                    embeddings[k] = m.backbone.embed(used)
                probs = m.probs_from_embedding(embeddings[k])
            else:
                probs = m.probs(used)
            out[MODEL_VARIANTS[key]] = [lab for lab, p, t in zip(m.labels, probs, m.thresholds)
                                        if p >= t]
        return out

    def predict(self, raw_sequence: str, model_key: str):
        if model_key not in self.models:
            raise ValueError(f"Unknown model: {model_key}")
        m = self.models[model_key]
        seq = clean_sequence(raw_sequence)
        used, truncated = truncate(seq, m.max_len)
        probs = m.probs(used)
        scores = [
            {"label": lab, "prob": round(float(p), 4), "threshold": t,
             "predicted": float(p) >= t}
            for lab, p, t in zip(m.labels, probs, m.thresholds)
        ]
        predicted = [s["label"] for s in sorted(scores, key=lambda s: -s["prob"])
                     if s["predicted"]]
        if not predicted:   # nothing above threshold: report the top label as tentative
            top = max(scores, key=lambda s: s["prob"])
            predicted_note = f"No compartment passed its threshold; the closest is {top['label']}."
        else:
            predicted_note = None
        return {
            "model": model_key,
            "model_name": MODEL_VARIANTS[model_key],
            "demo": m.demo,
            "length": len(seq),
            "truncated": truncated,
            "max_len": m.max_len,
            "predicted": predicted,
            "note": predicted_note,
            "scores": scores,
            "_sequence": seq,          # used by the explainer only; stripped from API output
        }