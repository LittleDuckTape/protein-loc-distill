"""
Analyse distributed runs (RQ3 scaling, RQ4 fault tolerance).

Reads every <run>.json written by coordinator.py in --runs and reports:
  RQ3  throughput, speedup S(N) = T1 / TN, efficiency E(N) = S(N) / N and the
       Karp-Flatt serial fraction per node count and mode; one-way ANOVA of
       throughput across node counts (dynamic, no failure); Welch t-test static
       vs dynamic at each N > 1.
  RQ4  for runs with an injected failure: detection latency, re-queued batches,
       time overhead vs failure-free runs with the same N and mode (Welch t-test),
       and the integrity check against single-GPU embeddings.

Usage:  python src/distributed/analyze.py --runs results/distributed
Outputs in --runs: distributed_runs.csv, distributed_stats.txt, fig_scaling.png
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy import stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/distributed")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.runs, "*.json"))):
        d = json.load(open(f))
        if "wall_seconds" not in d:
            continue
        fail = d.get("failures") or []
        integ = d.get("integrity") or {}
        rows.append({"run": d["run"], "model": d["model"], "mode": d["mode"], "nodes": d["workers"],
                     "failure": bool(fail), "proteins": d["proteins"], "wall_s": d["wall_seconds"],
                     "proteins_per_s": d["proteins_per_s"], "requeued": d.get("requeued_batches", 0),
                     "detection_latency_s": (fail[0].get("detection_latency") if fail else np.nan),
                     "max_abs_diff": integ.get("max_abs_diff_vs_single_gpu", np.nan),
                     "all_present": integ.get("all_batches_present", np.nan),
                     "devices": "; ".join(sorted(set(d.get("devices", {}).values()))),
                     "batches_per_worker": json.dumps(d.get("batches_per_worker", {}))})
    if not rows:
        raise SystemExit(f"No run summaries found in {args.runs}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.runs, "distributed_runs.csv"), index=False)
    L = [f"Distributed teacher serving: {len(df)} runs, model(s) {sorted(df.model.unique())}, "
         f"{df.proteins.iloc[0]} proteins per run", ""]

    ok = df[~df.failure]
    single = ok[ok.nodes == 1]
    if len(single):
        T1 = single.wall_s.mean()
        L += ["RQ3: scaling (failure-free runs; speedup relative to the mean 1-node time "
              f"{T1:.1f} s)", f"{'mode':8s} {'N':>2s} {'runs':>4s} {'proteins/s':>16s} {'speedup':>14s} "
              f"{'efficiency':>11s} {'serial frac':>11s}"]
        for (mode, n), g in ok.groupby(["mode", "nodes"]):
            S = T1 / g.wall_s
            E = S / n
            kf = ((1 / S - 1 / n) / (1 - 1 / n)).mean() if n > 1 else np.nan
            L.append(f"{mode:8s} {n:2d} {len(g):4d} {g.proteins_per_s.mean():8.2f} +- {g.proteins_per_s.std(ddof=1) if len(g) > 1 else 0:5.2f} "
                     f"{S.mean():6.2f} +- {S.std(ddof=1) if len(g) > 1 else 0:4.2f} {E.mean():11.2f} "
                     f"{'' if np.isnan(kf) else f'{kf:11.3f}'}")
        dyn = ok[(ok["mode"] == "dynamic") | (ok.nodes == 1)]
        groups = [g.proteins_per_s.values for _, g in dyn.groupby("nodes") if len(g) > 1]
        if len(groups) >= 2:
            F, p = stats.f_oneway(*groups)
            L += ["", f"One-way ANOVA of throughput across node counts (dynamic): F = {F:.2f}, p = {p:.4g}"]
        for n in sorted(ok.nodes.unique()):
            if n == 1:
                continue
            a = ok[(ok.nodes == n) & (ok["mode"] == "dynamic")].wall_s
            b = ok[(ok.nodes == n) & (ok["mode"] == "static")].wall_s
            if len(a) > 1 and len(b) > 1:
                t, p = stats.ttest_ind(a, b, equal_var=False)
                L.append(f"N={n}: dynamic {a.mean():.1f} s vs static {b.mean():.1f} s, Welch t = {t:.2f}, p = {p:.4g}")
    else:
        L.append("RQ3: no failure-free 1-node runs found, so speedup cannot be computed.")

    fl = df[df.failure]
    if len(fl):
        L += ["", "RQ4: injected node failure"]
        for (mode, n), g in fl.groupby(["mode", "nodes"]):
            base = ok[(ok["mode"] == mode) & (ok.nodes == n)].wall_s
            line = (f"{mode} N={n}: {len(g)} runs, detection latency {g.detection_latency_s.mean():.1f} s, "
                    f"re-queued {g.requeued.mean():.1f} batches, wall {g.wall_s.mean():.1f} s")
            if len(base):
                over = g.wall_s.mean() - base.mean()
                line += f" vs {base.mean():.1f} s without failure (+{over:.1f} s, {100 * over / base.mean():+.0f}%)"
                if len(base) > 1 and len(g) > 1:
                    t, p = stats.ttest_ind(g.wall_s, base, equal_var=False)
                    line += f", Welch t = {t:.2f}, p = {p:.4g}"
            L.append(line)
        if fl.max_abs_diff.notna().any():
            L.append(f"Integrity after failure: all batches present in {int(fl.all_present.sum())}/{len(fl)} runs; "
                     f"max abs difference vs single-GPU embeddings {fl.max_abs_diff.max():.5f} (float16 storage)")

    report = "\n".join(L)
    print(report)
    open(os.path.join(args.runs, "distributed_stats.txt"), "w").write(report + "\n")

    if len(single):
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        base = single.proteins_per_s.mean()
        ns = sorted(ok.nodes.unique())
        ax.plot(ns, [base * n for n in ns], ls="--", color="#9aa5ad", label="ideal (linear)")
        for mode, col in [("dynamic", "#0F4C5C"), ("static", "#E36414")]:
            g = ok[(ok["mode"] == mode) | (ok.nodes == 1)].groupby("nodes").proteins_per_s
            if len(g) > 1:
                m, s = g.mean(), g.std(ddof=1).fillna(0)
                ax.errorbar(m.index, m.values, yerr=s.values, marker="o", capsize=3, color=col, label=mode)
        ax.set_xticks(ns); ax.set_xlabel("Teacher nodes"); ax.set_ylabel("Throughput (proteins/s)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(os.path.join(args.runs, "fig_scaling.png"), dpi=300)


if __name__ == "__main__":
    main()