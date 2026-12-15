"""
Step 4 - teacher heads, knowledge distillation and statistics (RQ1, RQ2).

Reads the cached embeddings from embed.py. For each of the 5 DeepLoc folds as
test fold (the other 4 for training):
  1. trains a classification head on each frozen teacher (ESM-2-650M, ProtT5)
  2. trains five students on frozen ESM-2-8M embeddings:
       student_alone   true labels only                    (lower bound)
       kd_esm650       + soft targets from ESM-2-650M      (single teacher)
       kd_prott5       + soft targets from ProtT5          (single teacher)
       kd_equal        + average of both teachers          (multi-teacher, equal)
       kd_entropy      + entropy-weighted teachers         (multi-teacher, adaptive)
  3. evaluates on the test fold: exact-match accuracy, macro-F1, mean per-label MCC
Each student runs with 3 seeds. Then: mean +- SD, paired t-tests across folds,
McNemar's test on per-protein correctness, and a figure.

Loss (Hinton et al.):  L = a * BCE(y, s(z_s)) + (1 - a) * T^2 * BCE(p_bar, s(z_s / T))
Teacher weights:       w_k = exp(-H_k) / sum_j exp(-H_j), H_k = entropy of teacher k's
                       multi-label output for that protein (sum of per-label binary entropies).
Soft targets are cross-fitted: each training protein gets its teacher prediction from a
head trained on the OTHER training folds, so targets are not overconfident copies of labels.

Usage:  python src/distill.py --emb /content/drive/MyDrive/pld_emb --out results
        add --thresholds tuned for per-class decision thresholds chosen on the validation split
Outputs in --out: distill_runs.csv, distill_summary.csv, distill_stats.txt,
                  fig_distill_macro_f1.png
"""
import argparse, os, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from scipy import stats
from sklearn.metrics import f1_score, matthews_corrcoef

LABELS = ["Cytoplasm", "Nucleus", "Extracellular", "Cell membrane", "Mitochondrion",
          "Plastid", "Endoplasmic reticulum", "Lysosome/Vacuole", "Golgi apparatus",
          "Peroxisome"]
STUDENTS = ["student_alone", "kd_esm650", "kd_prott5", "kd_equal", "kd_entropy"]
TEACHERS = {"teacher_esm650": "esm2_650m", "teacher_prott5": "prott5"}


def head(d_in, d_out, hidden):
    return nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.ReLU(),
                         nn.Dropout(0.2), nn.Linear(hidden, d_out))


def bce(pred_logits, target, T=1.0):
    return nn.functional.binary_cross_entropy_with_logits(pred_logits / T, target)


def train(X, Y, soft, tr, va, seed, device, alpha=1.0, T=2.0, hidden=256,
          epochs=60, lr=1e-3, bs=256, patience=8, return_model=False):
    """Train one head. soft=None -> labels only. Early stopping on validation label loss.
    Returns logits for all proteins (and the trained head if return_model=True)."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xt = torch.tensor(X, device=device); Yt = torch.tensor(Y, dtype=torch.float32, device=device)
    St = torch.tensor(soft, dtype=torch.float32, device=device) if soft is not None else None
    model = head(X.shape[1], Y.shape[1], hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    tr_t = torch.tensor(tr, device=device); va_t = torch.tensor(va, device=device)
    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t), device=device)]
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            z = model(Xt[b])
            loss = alpha * bce(z, Yt[b])
            if St is not None and alpha < 1:
                loss = loss + (1 - alpha) * T * T * bce(z, St[b], T)
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = bce(model(Xt[va_t]), Yt[va_t]).item()
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        z = model(Xt).cpu().numpy()               # logits for ALL proteins
    return (z, model) if return_model else z


def tune_thresholds(Y, logits, grid=np.round(np.arange(0.05, 0.951, 0.05), 2)):
    """Per-class threshold that maximises F1 on the given (validation) proteins.
    Classes without positives keep 0.5."""
    p = sig(logits)
    thr = np.full(Y.shape[1], 0.5)
    for j in range(Y.shape[1]):
        if Y[:, j].sum() == 0:
            continue
        f1s = [f1_score(Y[:, j], (p[:, j] > t).astype(int), zero_division=0) for t in grid]
        thr[j] = grid[int(np.argmax(f1s))]
    return thr


def metrics(Y, logits, thr=None):
    thr = np.full(Y.shape[1], 0.5) if thr is None else thr
    P = (sig(logits) > thr).astype(int)
    return {
        "accuracy": float((P == Y).all(1).mean()),
        "macro_f1": float(f1_score(Y, P, average="macro", zero_division=0)),
        "mcc": float(np.mean([matthews_corrcoef(Y[:, j], P[:, j]) for j in range(Y.shape[1])])),
        **{f"f1_{l}": float(v) for l, v in zip(LABELS, f1_score(Y, P, average=None, zero_division=0))},
    }, (P == Y).all(1)


def sig(x):
    return 1 / (1 + np.exp(-x))


def entropy_weights(probs_list):
    """probs_list: [N x C] per teacher -> [N x K] weights (softmax of -summed binary entropy)."""
    eps = 1e-7
    H = np.stack([-(p * np.log(p + eps) + (1 - p) * np.log(1 - p + eps)).sum(1)
                  for p in probs_list], 1)   # sum over labels = entropy of the multi-label output
    e = np.exp(-H)
    return e / e.sum(1, keepdims=True)


def mcnemar(a, b):
    """Exact McNemar on paired correctness vectors a, b (bool)."""
    n01 = int((a & ~b).sum()); n10 = int((~a & b).sum())
    p = stats.binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/deeploc_clean.csv")
    ap.add_argument("--emb", default="embeddings")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--alphas", default="", help="grid of alphas, e.g. 0.3,0.5,0.7: chosen per fold and student on validation")
    ap.add_argument("--Ts", default="", help="grid of temperatures, e.g. 1,2,4: chosen per fold and student on validation")
    ap.add_argument("--thresholds", choices=["fixed", "tuned"], default="fixed",
                    help="fixed: 0.5 for every class; tuned: per-class thresholds chosen on the validation split")
    args = ap.parse_args()
    alphas = [float(x) for x in args.alphas.split(",") if x] or [args.alpha]
    Ts = [float(x) for x in args.Ts.split(",") if x] or [args.T]
    grid = [(a, t) for a in alphas for t in Ts]
    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.csv)
    Y = df[LABELS].values.astype(np.float32)
    fold = df["Partition"].values
    Xs = np.load(os.path.join(args.emb, "esm2_8m.npy"))
    Xt = {k: np.load(os.path.join(args.emb, f"{m}.npy")) for k, m in TEACHERS.items()}
    assert len(Xs) == len(df) and all(len(x) == len(df) for x in Xt.values()), "embedding rows != CSV rows"
    print(f"{len(df)} proteins, device {device}, seeds={args.seeds}, "
          + (f"T={args.T}, alpha={args.alpha}" if len(grid) == 1 else f"grid alpha {alphas} x T {Ts} (chosen on validation)"))

    def thresholds(z, va):
        return tune_thresholds(Y[va].astype(int), z[va]) if args.thresholds == "tuned" else None

    rows, correct, weight_log, thr_log, choice_log = [], {}, [], [], []
    for f in sorted(np.unique(fold)):
        te = np.where(fold == f)[0]
        rest = np.where(fold != f)[0]
        rng = np.random.RandomState(100 + f)
        va = rng.choice(rest, size=len(rest) // 10, replace=False)   # 10% of training folds
        tr = np.setdiff1d(rest, va)

        # 1. teacher heads: full-training head for the test fold, cross-fitted heads for training proteins
        tlog = {}
        train_folds = [g for g in sorted(np.unique(fold)) if g != f]
        for name, X in Xt.items():
            full = train(X, Y, None, tr, va, seed=0, device=device, hidden=512)
            z = full.copy()
            for g in train_folds:
                inner = np.where((fold != f) & (fold != g))[0]
                r2 = np.random.RandomState(200 + 10 * f + g)
                iva = r2.choice(inner, size=len(inner) // 10, replace=False)
                itr = np.setdiff1d(inner, iva)
                zg = train(X, Y, None, itr, iva, seed=0, device=device, hidden=512)
                z[fold == g] = zg[fold == g]
            tlog[name] = z
            thr = thresholds(full, va)
            m, c = metrics(Y[te].astype(int), full[te], thr)
            rows.append({"fold": f, "seed": 0, "model": name, **m})
            if thr is not None:
                thr_log.append({"fold": f, "seed": 0, "model": name, **dict(zip(LABELS, thr))})
            correct.setdefault(name, {})[f] = c
            print(f"fold {f} {name:16s} macro-F1 {m['macro_f1']:.3f}")

        # soft targets (the temperature also softens the teachers' outputs, so one set per T)
        w = entropy_weights([sig(tlog["teacher_esm650"]), sig(tlog["teacher_prott5"])])
        weight_log.append([w[te, 0].mean(), (np.abs(w[te, 0] - 0.5) > 0.1).mean()])

        def soft_for(T):
            p1, p2 = sig(tlog["teacher_esm650"] / T), sig(tlog["teacher_prott5"] / T)
            return {"student_alone": None, "kd_esm650": p1, "kd_prott5": p2,
                    "kd_equal": 0.5 * p1 + 0.5 * p2,
                    "kd_entropy": w[:, :1] * p1 + w[:, 1:] * p2}
        softs = {T: soft_for(T) for T in sorted({t for _, t in grid})}

        # choose (alpha, T) for each distilled student on the VALIDATION proteins only (seed 0);
        # the test fold is never looked at here
        chosen = {"student_alone": (1.0, grid[0][1])}
        for name in STUDENTS[1:]:
            if len(grid) == 1:
                chosen[name] = grid[0]
                continue
            scores = []
            for a, T in grid:
                z = train(Xs, Y, softs[T][name], tr, va, seed=0, device=device, alpha=a, T=T)
                thr = tune_thresholds(Y[va].astype(int), z[va])
                scores.append(metrics(Y[va].astype(int), z[va], thr)[0]["macro_f1"])
            chosen[name] = grid[int(np.argmax(scores))]
            choice_log.append({"fold": f, "model": name, "alpha": chosen[name][0], "T": chosen[name][1],
                               "val_macro_f1": round(max(scores), 4),
                               **{f"val_a{a}_T{T}": round(sc, 4) for (a, T), sc in zip(grid, scores)}})
            print(f"fold {f} {name}: chose alpha={chosen[name][0]}, T={chosen[name][1]} "
                  f"(validation macro-F1 {max(scores):.3f})")

        # 2. students
        for s in range(args.seeds):
            for name in STUDENTS:
                a, T = chosen[name]
                z = train(Xs, Y, softs[T][name], tr, va, seed=s, device=device, alpha=a, T=T)
                thr = thresholds(z, va)
                m, c = metrics(Y[te].astype(int), z[te], thr)
                rows.append({"fold": f, "seed": s, "model": name, **m})
                if thr is not None:
                    thr_log.append({"fold": f, "seed": s, "model": name, **dict(zip(LABELS, thr))})
                if s == 0:
                    correct.setdefault(name, {})[f] = c
            print(f"fold {f} students seed {s}: " + ", ".join(
                f"{r['model']} {r['macro_f1']:.3f}" for r in rows[-len(STUDENTS):]))

    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(args.out, "distill_runs.csv"), index=False)
    if thr_log:
        pd.DataFrame(thr_log).to_csv(os.path.join(args.out, "distill_thresholds.csv"), index=False)
    if choice_log:
        pd.DataFrame(choice_log).to_csv(os.path.join(args.out, "distill_alpha_T_choices.csv"), index=False)
    order = STUDENTS + list(TEACHERS)
    summ = runs.groupby("model")[["accuracy", "macro_f1", "mcc"]].agg(["mean", "std"]).reindex(order)
    summ.to_csv(os.path.join(args.out, "distill_summary.csv"))

    # 3. statistics: paired t-test across folds (seed-averaged), McNemar on pooled test proteins
    fm = runs.groupby(["model", "fold"])[["macro_f1", "mcc"]].mean()
    pooled = {k: np.concatenate([v[f] for f in sorted(v)]) for k, v in correct.items()}
    comps = [("RQ1", "kd_equal", "kd_esm650"), ("RQ1", "kd_equal", "kd_prott5"),
             ("RQ1", "kd_entropy", "kd_esm650"), ("RQ1", "kd_entropy", "kd_prott5"),
             ("RQ2", "kd_entropy", "kd_equal"),
             ("vs baseline", "kd_entropy", "student_alone"), ("vs baseline", "kd_equal", "student_alone")]
    thr_txt = "per-class thresholds tuned on validation" if args.thresholds == "tuned" else "threshold 0.5"
    hp_txt = (f"T={args.T}, alpha={args.alpha}" if len(grid) == 1
              else f"alpha in {alphas} x T in {Ts}, chosen per fold and student on validation")
    lines = [f"Distillation results ({len(df)} proteins, 5 folds x {args.seeds} seeds, {hp_txt}, {thr_txt})", ""]
    if choice_log:
        ch = pd.DataFrame(choice_log)
        lines.append("Chosen (alpha, T) per fold:")
        for name in STUDENTS[1:]:
            c = ch[ch.model == name]
            lines.append(f"  {name:12s} " + ", ".join(f"fold {r.fold}: ({r.alpha:g}, {r.T:g})" for r in c.itertuples()))
        lines.append("")
    lines.append(f"{'model':16s} {'accuracy':>16s} {'macro-F1':>16s} {'MCC':>16s}")
    for mdl in order:
        r = summ.loc[mdl]
        lines.append(f"{mdl:16s} " + " ".join(f"{r[(k, 'mean')]:.3f} +- {r[(k, 'std')]:.3f}".rjust(16)
                                               for k in ["accuracy", "macro_f1", "mcc"]))
    lines += ["", "Paired t-tests across the 5 folds (macro-F1, seed-averaged) and exact McNemar (exact-match correctness, seed 0):"]
    for rq, a, b in comps:
        x, y = fm.loc[a]["macro_f1"].values, fm.loc[b]["macro_f1"].values
        t, p = stats.ttest_rel(x, y)
        n01, n10, pm = mcnemar(pooled[a], pooled[b])
        lines.append(f"[{rq}] {a} vs {b}: dF1 = {np.mean(x - y):+.4f}, t = {t:.2f}, p = {p:.4f} | "
                     f"McNemar only-{a} {n01}, only-{b} {n10}, p = {pm:.4g}")
    pc = runs.groupby("model")[[f"f1_{l}" for l in LABELS]].mean().reindex(order)
    lines += ["", "Mean F1 per compartment:", f"{'compartment':24s}" + "".join(f"{m_[:14]:>15s}" for m_ in order)]
    for l in LABELS:
        lines.append(f"{l:24s}" + "".join(f"{pc.loc[m_, 'f1_' + l]:15.3f}" for m_ in order))
    wm = np.mean(weight_log, 0)
    lines += ["", f"Entropy weights on test proteins: mean weight ESM-2-650M {wm[0]:.3f}, ProtT5 {1 - wm[0]:.3f}; "
                  f"{wm[1]:.1%} of proteins have one teacher weighted above 0.6"]
    report = "\n".join(lines)
    print("\n" + report)
    open(os.path.join(args.out, "distill_stats.txt"), "w").write(report + "\n")

    # figure
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = {"student_alone": "Student alone", "kd_esm650": "KD: ESM-2-650M", "kd_prott5": "KD: ProtT5",
             "kd_equal": "KD: both, equal", "kd_entropy": "KD: both, entropy",
             "teacher_esm650": "Teacher ESM-2-650M", "teacher_prott5": "Teacher ProtT5"}
    mean = summ[("macro_f1", "mean")].values; sd = summ[("macro_f1", "std")].fillna(0).values
    cols = ["#9aa5ad"] + ["#2a9d8f"] * 2 + ["#0F4C5C"] * 2 + ["#E36414"] * 2
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(range(len(order))[::-1], mean, xerr=sd, color=cols, height=0.65, capsize=3)
    ax.set_yticks(range(len(order))[::-1]); ax.set_yticklabels([names[o] for o in order])
    for i, (m_, s_) in enumerate(zip(mean, sd)):
        ax.text(m_ + s_ + 0.005, len(order) - 1 - i, f"{m_:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Macro-F1 on held-out fold (mean ± SD)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "fig_distill_macro_f1.png"), dpi=300)
    print(f"\nSaved results to {args.out}/")


if __name__ == "__main__":
    main()