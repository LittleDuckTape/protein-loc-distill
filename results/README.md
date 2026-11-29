# Results

- baseline/  Milestone: data statistics and a preliminary student-alone baseline (3,000 proteins, logistic regression).
- fixed/     Distillation experiments, all 28,303 proteins, 5 folds x 3 seeds, decision threshold 0.5 (ablation).
- tuned/     Same experiments with per-class thresholds tuned on the validation split (main results).
- timing/    Single-GPU embedding speed per model (Tesla T4), the single-node baseline for RQ3.

Embeddings (.npy) are not stored here because of their size; regenerate them with src/embed.py.